"""Pure-NumPy nonlinear exponential decay curve fitting and nonparametric bootstrap CIs.

Ported and adapted from:
  - ../scruple/src/scruple/halflife/fitting.py @ 3df7b23
    sha256: 06c1249c20631bc2a40eb253b6564e299b0b14d13429be52ad10528b677972bc

Fits the three-parameter asymptotic exponential model:
    y(k) = y_inf + (y_0 - y_inf) * exp(-lambda * k),    lambda > 0
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Literal

import numpy as np

LN2: float = math.log(2.0)
LAMBDA_MIN: float = 1e-5
LAMBDA_MAX: float = 25.0


@dataclass(frozen=True)
class DecayFitResult:
    """Structured parameter estimates, goodness-of-fit, and 95% bootstrap CIs."""

    lambda_hat: float
    half_life: float
    y_0_hat: float
    y_inf_hat: float
    r_squared: float
    rmse: float
    ci_95_lambda: tuple[float, float]
    ci_95_half_life: tuple[float, float]
    converged: bool
    method_used: str

    def predict(self, k: float | np.ndarray) -> float | np.ndarray:
        """Evaluate fitted curve `y_inf + (y_0 - y_inf) * exp(-lambda_hat * k)`."""
        if isinstance(k, (int, float)):
            return float(
                self.y_inf_hat
                + (self.y_0_hat - self.y_inf_hat) * math.exp(-self.lambda_hat * float(k))
            )
        k_arr = np.asarray(k, dtype=np.float64)
        return self.y_inf_hat + (self.y_0_hat - self.y_inf_hat) * np.exp(-self.lambda_hat * k_arr)

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["ci_95_lambda"] = list(self.ci_95_lambda)
        d["ci_95_half_life"] = list(self.ci_95_half_life)
        return d


def evaluate_decay_curve(
    k: np.ndarray,
    lambda_val: float,
    y_0: float,
    y_inf: float,
) -> np.ndarray:
    """Evaluate `y(k) = y_inf + (y_0 - y_inf) * exp(-lambda * k)` safely."""
    k_arr = np.asarray(k, dtype=np.float64)
    exponent = np.clip(-float(lambda_val) * k_arr, -700.0, 50.0)
    return float(y_inf) + (float(y_0) - float(y_inf)) * np.exp(exponent)


def _sse(k: np.ndarray, y: np.ndarray, lam: float, y_0: float, y_inf: float) -> float:
    pred = evaluate_decay_curve(k, lam, y_0, y_inf)
    diff = pred - y
    return float(np.dot(diff, diff))


def _multigrid_init(
    k: np.ndarray,
    y: np.ndarray,
    *,
    lam_min: float = LAMBDA_MIN,
    lam_max: float = LAMBDA_MAX,
) -> tuple[float, float, float, float]:
    k_span = max(float(np.max(k) - np.min(k)), 1.0)
    grid_lo = max(lam_min, 0.02 / k_span)
    grid_hi = min(lam_max, 12.0 / max(float(np.min(np.diff(np.unique(k)))) if np.unique(k).size > 1 else 1.0, 0.25))
    if grid_hi <= grid_lo:
        grid_lo, grid_hi = 1e-3, 5.0

    lam_grid_vp = np.geomspace(grid_lo, grid_hi, num=96)
    exponents = np.clip(-lam_grid_vp[:, None] * k[None, :], -700.0, 50.0)
    g_mat = np.exp(exponents)
    g_mean = np.mean(g_mat, axis=1, keepdims=True)
    y_mean = float(np.mean(y))
    g_centered = g_mat - g_mean
    y_centered = y - y_mean

    denom = np.sum(g_centered * g_centered, axis=1)
    valid = denom > 1e-18
    delta_vp = np.zeros_like(lam_grid_vp)
    delta_vp[valid] = (g_centered[valid] @ y_centered) / denom[valid]
    y_inf_vp = y_mean - delta_vp * g_mean[:, 0]
    y_0_vp = y_inf_vp + delta_vp

    preds_vp = y_inf_vp[:, None] + delta_vp[:, None] * g_mat
    sse_vp = np.sum((preds_vp - y[None, :]) ** 2, axis=1)
    best_vp_idx = int(np.argmin(sse_vp))
    best_lam = float(lam_grid_vp[best_vp_idx])
    best_y0 = float(y_0_vp[best_vp_idx])
    best_yinf = float(y_inf_vp[best_vp_idx])
    best_sse = float(sse_vp[best_vp_idx])

    y_min, y_max = float(np.min(y)), float(np.max(y))
    y_span = max(y_max - y_min, 1e-6)
    lam_grid_2d = np.geomspace(grid_lo, grid_hi, num=32)
    y_inf_grid = np.linspace(y_min - 0.35 * y_span, y_max + 0.35 * y_span, num=21)

    g_2d = np.exp(np.clip(-lam_grid_2d[:, None] * k[None, :], -700.0, 50.0))
    g_norm_sq = np.maximum(np.sum(g_2d * g_2d, axis=1), 1e-18)
    y_shifted = y[None, :] - y_inf_grid[:, None]
    delta_2d = (g_2d @ y_shifted.T) / g_norm_sq[:, None]
    resid_2d = y_inf_grid[None, :, None] + delta_2d[:, :, None] * g_2d[:, None, :] - y[None, None, :]
    sse_2d = np.sum(resid_2d * resid_2d, axis=2)
    flat_idx = int(np.argmin(sse_2d))
    l_idx, m_idx = divmod(flat_idx, y_inf_grid.shape[0])
    cand_sse = float(sse_2d[l_idx, m_idx])
    if cand_sse < best_sse:
        best_lam = float(lam_grid_2d[l_idx])
        best_yinf = float(y_inf_grid[m_idx])
        best_y0 = float(best_yinf + delta_2d[l_idx, m_idx])
        best_sse = cand_sse

    best_lam = float(np.clip(best_lam, lam_min, lam_max))
    return best_lam, best_y0, best_yinf, best_sse


def _levenberg_marquardt(
    k: np.ndarray,
    y: np.ndarray,
    init_lam: float,
    init_y0: float,
    init_yinf: float,
    *,
    max_iter: int = 80,
    lam_min: float = LAMBDA_MIN,
    lam_max: float = LAMBDA_MAX,
) -> tuple[float, float, float, float, bool]:
    eta_min, eta_max = math.log(lam_min), math.log(lam_max)
    eta = float(np.clip(math.log(max(init_lam, lam_min)), eta_min, eta_max))
    y_0 = float(init_y0)
    y_inf = float(init_yinf)

    lam = math.exp(eta)
    exp_vec = np.exp(np.clip(-lam * k, -700.0, 50.0))
    resid = (y_inf + (y_0 - y_inf) * exp_vec) - y
    curr_sse = float(np.dot(resid, resid))

    mu = 1e-3
    eye3 = np.eye(3, dtype=np.float64)
    converged = False

    for _ in range(max_iter):
        lam = math.exp(eta)
        exp_vec = np.exp(np.clip(-lam * k, -700.0, 50.0))
        resid = (y_inf + (y_0 - y_inf) * exp_vec) - y

        jac = np.empty((k.shape[0], 3), dtype=np.float64)
        jac[:, 0] = -(y_0 - y_inf) * k * exp_vec * lam
        jac[:, 1] = exp_vec
        jac[:, 2] = 1.0 - exp_vec

        grad = jac.T @ resid
        if float(np.max(np.abs(grad))) < 1e-12:
            converged = True
            break

        jtj = jac.T @ jac
        diag_scale = np.diag(np.diag(jtj)) + eye3
        lhs = jtj + mu * diag_scale
        try:
            step = np.linalg.solve(lhs, -grad)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(lhs, -grad, rcond=None)

        cand_eta = float(np.clip(eta + float(step[0]), eta_min, eta_max))
        cand_y0 = float(y_0 + float(step[1]))
        cand_yinf = float(y_inf + float(step[2]))
        cand_lam = math.exp(cand_eta)
        cand_sse = _sse(k, y, cand_lam, cand_y0, cand_yinf)

        if cand_sse < curr_sse:
            rel_sse_change = abs(curr_sse - cand_sse) / max(curr_sse, 1.0)
            step_norm = max(abs(cand_eta - eta), abs(cand_y0 - y_0), abs(cand_yinf - y_inf))
            eta, y_0, y_inf, curr_sse = cand_eta, cand_y0, cand_yinf, cand_sse
            mu = max(1e-12, mu / 3.0)
            if step_norm < 1e-11 or (rel_sse_change < 1e-15 and step_norm < 1e-8):
                converged = True
                break
        else:
            mu *= 5.0
            if mu > 1e10:
                break

    final_lam = float(np.clip(math.exp(eta), lam_min, lam_max))
    hit_bound = math.isclose(final_lam, lam_min, rel_tol=1e-4) or math.isclose(final_lam, lam_max, rel_tol=1e-4)
    if hit_bound and curr_sse > 1e-12:
        converged = False
    return final_lam, y_0, y_inf, curr_sse, converged


def _nelder_mead_simplex(
    k: np.ndarray,
    y: np.ndarray,
    init_lam: float,
    init_y0: float,
    init_yinf: float,
    *,
    max_iter: int = 160,
    lam_min: float = LAMBDA_MIN,
    lam_max: float = LAMBDA_MAX,
) -> tuple[float, float, float, float, bool]:
    eta_min, eta_max = math.log(lam_min), math.log(lam_max)
    x0 = np.array(
        [
            float(np.clip(math.log(max(init_lam, lam_min)), eta_min, eta_max)),
            float(init_y0),
            float(init_yinf),
        ],
        dtype=np.float64,
    )

    def obj(theta: np.ndarray) -> float:
        eta_c = float(np.clip(theta[0], eta_min, eta_max))
        penalty = 0.0
        if theta[0] < eta_min:
            penalty = 1e4 * ((eta_min - float(theta[0])) ** 2)
        elif theta[0] > eta_max:
            penalty = 1e4 * ((float(theta[0]) - eta_max) ** 2)
        return _sse(k, y, math.exp(eta_c), float(theta[1]), float(theta[2])) + penalty

    y_scale = max(float(np.ptp(y)), 1e-3)
    deltas = np.array([0.06, 0.03 * y_scale, 0.03 * y_scale], dtype=np.float64)
    simplex = np.tile(x0, (4, 1))
    for j in range(3):
        simplex[j + 1, j] += deltas[j]

    f_vals = np.array([obj(v) for v in simplex], dtype=np.float64)
    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5
    converged = False

    for _ in range(max_iter):
        order = np.argsort(f_vals)
        simplex = simplex[order]
        f_vals = f_vals[order]

        diam = float(np.max(np.abs(simplex[1:] - simplex[0])))
        f_spread = float(abs(f_vals[-1] - f_vals[0]))
        if diam < 1e-10 and f_spread < 1e-16:
            converged = True
            break

        centroid = np.mean(simplex[:-1], axis=0)
        x_r = centroid + alpha * (centroid - simplex[-1])
        f_r = obj(x_r)

        if f_vals[0] <= f_r < f_vals[-2]:
            simplex[-1], f_vals[-1] = x_r, f_r
            continue

        if f_r < f_vals[0]:
            x_e = centroid + gamma * (x_r - centroid)
            f_e = obj(x_e)
            if f_e < f_r:
                simplex[-1], f_vals[-1] = x_e, f_e
            else:
                simplex[-1], f_vals[-1] = x_r, f_r
            continue

        if f_r < f_vals[-1]:
            x_c = centroid + rho * (x_r - centroid)
            f_c = obj(x_c)
            if f_c <= f_r:
                simplex[-1], f_vals[-1] = x_c, f_c
                continue
        else:
            x_c = centroid - rho * (x_r - centroid)
            f_c = obj(x_c)
            if f_c < f_vals[-1]:
                simplex[-1], f_vals[-1] = x_c, f_c
                continue

        best_v = simplex[0]
        for idx in range(1, 4):
            simplex[idx] = best_v + sigma * (simplex[idx] - best_v)
            f_vals[idx] = obj(simplex[idx])

    order = np.argsort(f_vals)
    best = simplex[order[0]]
    lam = float(np.clip(math.exp(float(best[0])), lam_min, lam_max))
    y_0 = float(best[1])
    y_inf = float(best[2])
    return lam, y_0, y_inf, _sse(k, y, lam, y_0, y_inf), converged


def _log_linear_ols_fallback(
    k: np.ndarray,
    y: np.ndarray,
    *,
    lam_min: float = LAMBDA_MIN,
    lam_max: float = LAMBDA_MAX,
) -> tuple[float, float, float, float]:
    y_span = float(np.ptp(y))
    if y_span < 1e-11 or k.shape[0] < 2:
        mean_y = float(np.mean(y))
        lam_default = 0.5
        return lam_default, mean_y, mean_y, _sse(k, y, lam_default, mean_y, mean_y)

    slope_est = float(np.polyfit(k, y, 1)[0])
    if slope_est <= 0.0:
        y_inf_est = float(np.min(y) - 0.05 * y_span)
        shifted = np.maximum(y - y_inf_est, 1e-9)
        sign = 1.0
    else:
        y_inf_est = float(np.max(y) + 0.05 * y_span)
        shifted = np.maximum(y_inf_est - y, 1e-9)
        sign = -1.0

    log_s = np.log(shifted)
    weights = shifted * shifted
    w_sum = max(float(np.sum(weights)), 1e-18)
    k_bar = float(np.sum(weights * k) / w_sum)
    ls_bar = float(np.sum(weights * log_s) / w_sum)
    denom = float(np.sum(weights * ((k - k_bar) ** 2)))
    if denom <= 1e-18:
        lam = 0.5
        amp = float(y[0] - y_inf_est)
    else:
        raw_slope = float(np.sum(weights * (k - k_bar) * (log_s - ls_bar)) / denom)
        lam = float(np.clip(-raw_slope, max(lam_min, 1e-3), lam_max))
        intercept = ls_bar + lam * k_bar
        amp = sign * math.exp(min(intercept, 40.0))

    g = np.exp(np.clip(-lam * k, -700.0, 50.0))
    g_bar = float(np.mean(g))
    y_bar = float(np.mean(y))
    g_var = float(np.sum((g - g_bar) ** 2))
    if g_var > 1e-18:
        delta = float(np.sum((g - g_bar) * (y - y_bar)) / g_var)
        y_inf = y_bar - delta * g_bar
        y_0 = y_inf + delta
    else:
        y_inf = y_inf_est
        y_0 = y_inf_est + amp

    return lam, y_0, y_inf, _sse(k, y, lam, y_0, y_inf)


def _batched_bootstrap_refit(
    k_boot: np.ndarray,
    y_boot: np.ndarray,
    point_lam: float,
    point_y0: float,
    point_yinf: float,
    *,
    lam_min: float = LAMBDA_MIN,
    lam_max: float = LAMBDA_MAX,
    n_iter: int = 32,
) -> np.ndarray:
    b_count, n_obs = y_boot.shape
    eta_min, eta_max = math.log(lam_min), math.log(lam_max)

    if k_boot.ndim == 1:
        k_mat = np.broadcast_to(k_boot[None, :], (b_count, n_obs))
        k_span = max(float(np.max(k_boot) - np.min(k_boot)), 1.0)
    else:
        k_mat = k_boot
        k_span = max(float(np.max(k_mat) - np.min(k_mat)), 1.0)

    lam_grid = np.geomspace(max(lam_min, 0.02 / k_span), min(lam_max, 12.0), num=64)

    if k_boot.ndim == 1:
        g_grid = np.exp(np.clip(-lam_grid[:, None] * k_boot[None, :], -700.0, 50.0))
        g_mean = np.mean(g_grid, axis=1, keepdims=True)
        gc = g_grid - g_mean
        g_denom = np.maximum(np.sum(gc * gc, axis=1), 1e-18)
        y_mean = np.mean(y_boot, axis=1, keepdims=True)
        yc = y_boot - y_mean
        delta = (yc @ gc.T) / g_denom[None, :]
        y_inf_cand = y_mean - delta * g_mean[:, 0][None, :]
        yc_norm_sq = np.sum(yc * yc, axis=1, keepdims=True)
        sse_grid = np.maximum(0.0, yc_norm_sq - (delta * delta) * g_denom[None, :])
    else:
        g_grid = np.exp(np.clip(-lam_grid[None, :, None] * k_mat[:, None, :], -700.0, 50.0))
        g_mean = np.mean(g_grid, axis=2, keepdims=True)
        gc = g_grid - g_mean
        g_denom = np.maximum(np.sum(gc * gc, axis=2), 1e-18)
        y_mean = np.mean(y_boot, axis=1, keepdims=True)
        yc = y_boot - y_mean
        delta = np.einsum("bmn,bn->bm", gc, yc) / g_denom
        y_inf_cand = y_mean - delta * g_mean[:, :, 0]
        yc_norm_sq = np.sum(yc * yc, axis=1, keepdims=True)
        sse_grid = np.maximum(0.0, yc_norm_sq - (delta * delta) * g_denom)

    best_m = np.argmin(sse_grid, axis=1)
    b_idx = np.arange(b_count)
    lam_init = lam_grid[best_m]
    delta_init = delta[b_idx, best_m]
    yinf_init = y_inf_cand[b_idx, best_m]
    y0_init = yinf_init + delta_init
    sse_curr = sse_grid[b_idx, best_m]

    exp_pt = np.exp(np.clip(-point_lam * k_mat, -700.0, 50.0))
    pred_pt = point_yinf + (point_y0 - point_yinf) * exp_pt
    sse_pt = np.sum((pred_pt - y_boot) ** 2, axis=1)
    use_pt = sse_pt < sse_curr

    eta = np.where(use_pt, math.log(point_lam), np.log(np.clip(lam_init, lam_min, lam_max)))
    y0 = np.where(use_pt, point_y0, y0_init)
    yinf = np.where(use_pt, point_yinf, yinf_init)
    sse_curr = np.where(use_pt, sse_pt, sse_curr)

    mu = np.full(b_count, 1e-3, dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)[None, :, :]

    for _ in range(n_iter):
        lam = np.exp(eta)
        exp_vec = np.exp(np.clip(-lam[:, None] * k_mat, -700.0, 50.0))
        resid = (yinf[:, None] + (y0 - yinf)[:, None] * exp_vec) - y_boot

        jac = np.empty((b_count, n_obs, 3), dtype=np.float64)
        jac[:, :, 0] = -((y0 - yinf) * lam)[:, None] * k_mat * exp_vec
        jac[:, :, 1] = exp_vec
        jac[:, :, 2] = 1.0 - exp_vec

        grad = np.einsum("bni,bn->bi", jac, resid)
        jtj = np.einsum("bni,bnj->bij", jac, jac)
        diag_jtj = np.zeros_like(jtj)
        diag_jtj[:, 0, 0] = jtj[:, 0, 0] + 1.0
        diag_jtj[:, 1, 1] = jtj[:, 1, 1] + 1.0
        diag_jtj[:, 2, 2] = jtj[:, 2, 2] + 1.0

        lhs = jtj + mu[:, None, None] * diag_jtj + 1e-12 * eye3
        step = np.linalg.solve(lhs, -grad[..., None])[..., 0]

        cand_eta = np.clip(eta + step[:, 0], eta_min, eta_max)
        cand_y0 = y0 + step[:, 1]
        cand_yinf = yinf + step[:, 2]
        cand_lam = np.exp(cand_eta)
        cand_exp = np.exp(np.clip(-cand_lam[:, None] * k_mat, -700.0, 50.0))
        cand_pred = cand_yinf[:, None] + (cand_y0 - cand_yinf)[:, None] * cand_exp
        cand_sse = np.sum((cand_pred - y_boot) ** 2, axis=1)

        improved = cand_sse < sse_curr
        eta = np.where(improved, cand_eta, eta)
        y0 = np.where(improved, cand_y0, y0)
        yinf = np.where(improved, cand_yinf, yinf)
        sse_curr = np.where(improved, cand_sse, sse_curr)
        mu = np.where(improved, np.maximum(1e-11, mu / 3.0), np.minimum(1e10, mu * 5.0))

    return np.clip(np.exp(eta), lam_min, lam_max)


def fit_exponential_decay(
    k: np.ndarray | list[float] | tuple[float, ...],
    y: np.ndarray | list[float] | tuple[float, ...],
    *,
    n_bootstrap: int = 300,
    seed: int = 42,
    bootstrap_mode: Literal["residual", "pairs"] = "residual",
    lam_min: float = LAMBDA_MIN,
    lam_max: float = LAMBDA_MAX,
) -> DecayFitResult:
    """Fit `y(k) = y_inf + (y_0 - y_inf) * exp(-lambda * k)` with 95% bootstrap CIs."""
    k_arr = np.asarray(k, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)

    if k_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(f"Length mismatch: k has {k_arr.shape[0]} points, y has {y_arr.shape[0]} points.")
    if k_arr.shape[0] < 3:
        raise ValueError("At least 3 observations are required to fit 3-parameter decay.")
    if not (np.all(np.isfinite(k_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("Input arrays `k` and `y` must contain only finite values.")

    n_obs = k_arr.shape[0]
    y_ptp = float(np.ptp(y_arr))
    ss_tot = float(np.sum((y_arr - float(np.mean(y_arr))) ** 2))

    if y_ptp < 1e-11 or ss_tot < 1e-22:
        lam_fb, y0_fb, yinf_fb, sse_fb = _log_linear_ols_fallback(k_arr, y_arr, lam_min=lam_min, lam_max=lam_max)
        hl_fb = LN2 / lam_fb
        rmse_fb = math.sqrt(max(0.0, sse_fb / n_obs))
        return DecayFitResult(
            lambda_hat=lam_fb,
            half_life=hl_fb,
            y_0_hat=y0_fb,
            y_inf_hat=yinf_fb,
            r_squared=1.0 if sse_fb <= 1e-22 else 0.0,
            rmse=rmse_fb,
            ci_95_lambda=(lam_fb, lam_fb),
            ci_95_half_life=(hl_fb, hl_fb),
            converged=False,
            method_used="log_linear_ols_fallback",
        )

    init_lam, init_y0, init_yinf, init_sse = _multigrid_init(k_arr, y_arr, lam_min=lam_min, lam_max=lam_max)
    lm_lam, lm_y0, lm_yinf, lm_sse, lm_conv = _levenberg_marquardt(
        k_arr, y_arr, init_lam, init_y0, init_yinf, lam_min=lam_min, lam_max=lam_max
    )

    best_lam, best_y0, best_yinf, best_sse = lm_lam, lm_y0, lm_yinf, lm_sse
    converged = lm_conv
    if init_sse < best_sse:
        best_lam, best_y0, best_yinf, best_sse = init_lam, init_y0, init_yinf, init_sse

    nm_lam, nm_y0, nm_yinf, nm_sse, nm_conv = _nelder_mead_simplex(
        k_arr, y_arr, best_lam, best_y0, best_yinf, lam_min=lam_min, lam_max=lam_max
    )
    if nm_sse <= best_sse - 1e-18 or (not converged and nm_sse <= best_sse * 1.000001):
        best_lam, best_y0, best_yinf, best_sse = nm_lam, nm_y0, nm_yinf, nm_sse
        converged = bool(lm_conv or nm_conv)
        method_used = "levenberg_marquardt+nelder_mead" if lm_conv else "nelder_mead"
    else:
        method_used = "levenberg_marquardt+nelder_mead"

    r2_prelim = 1.0 - (best_sse / ss_tot)
    if (not converged and r2_prelim < 0.25) or not math.isfinite(best_sse):
        fb_lam, fb_y0, fb_yinf, fb_sse = _log_linear_ols_fallback(k_arr, y_arr, lam_min=lam_min, lam_max=lam_max)
        if fb_sse <= best_sse or not math.isfinite(best_sse):
            best_lam, best_y0, best_yinf, best_sse = fb_lam, fb_y0, fb_yinf, fb_sse
            converged = False
            method_used = "log_linear_ols_fallback"

    y_hat = evaluate_decay_curve(k_arr, best_lam, best_y0, best_yinf)
    residuals = y_arr - y_hat
    ss_res = float(np.dot(residuals, residuals))
    rmse = math.sqrt(max(0.0, ss_res / n_obs))
    r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-24 else 1.0
    half_life = LN2 / best_lam

    if n_bootstrap <= 0 or rmse < 1e-13:
        return DecayFitResult(
            lambda_hat=best_lam,
            half_life=half_life,
            y_0_hat=best_y0,
            y_inf_hat=best_yinf,
            r_squared=r_squared,
            rmse=rmse,
            ci_95_lambda=(best_lam, best_lam),
            ci_95_half_life=(half_life, half_life),
            converged=converged,
            method_used=method_used,
        )

    rng = np.random.default_rng(seed)
    if bootstrap_mode == "pairs":
        pair_idx = rng.integers(0, n_obs, size=(n_bootstrap, n_obs))
        boot_lambdas = _batched_bootstrap_refit(
            k_arr[pair_idx], y_arr[pair_idx], best_lam, best_y0, best_yinf, lam_min=lam_min, lam_max=lam_max
        )
    elif bootstrap_mode == "residual":
        exp_vec = np.exp(np.clip(-best_lam * k_arr, -700.0, 50.0))
        jac = np.empty((n_obs, 3), dtype=np.float64)
        jac[:, 0] = -(best_y0 - best_yinf) * k_arr * exp_vec * best_lam
        jac[:, 1] = exp_vec
        jac[:, 2] = 1.0 - exp_vec
        jtj_reg = jac.T @ jac + 1e-10 * np.eye(3, dtype=np.float64)
        hat_diag = np.clip(np.einsum("ni,ij,nj->n", jac, np.linalg.inv(jtj_reg), jac), 0.0, 0.80)
        studentized = residuals / np.sqrt(1.0 - hat_diag)
        centered = studentized - float(np.mean(studentized))
        df = max(1, n_obs - 3)
        adj_residuals = centered * (1.0 + 1.20 / max(2.0, float(df)))
        res_idx = rng.integers(0, n_obs, size=(n_bootstrap, n_obs))
        y_boot = y_hat[None, :] + adj_residuals[res_idx]
        boot_lambdas = _batched_bootstrap_refit(
            k_arr, y_boot, best_lam, best_y0, best_yinf, lam_min=lam_min, lam_max=lam_max
        )
    else:
        raise ValueError(f"Unsupported bootstrap_mode {bootstrap_mode!r}")

    boot_half_lives = LN2 / boot_lambdas
    lam_lo, lam_hi = np.percentile(boot_lambdas, [2.5, 97.5])
    hl_lo, hl_hi = np.percentile(boot_half_lives, [2.5, 97.5])

    return DecayFitResult(
        lambda_hat=best_lam,
        half_life=half_life,
        y_0_hat=best_y0,
        y_inf_hat=best_yinf,
        r_squared=r_squared,
        rmse=rmse,
        ci_95_lambda=(float(lam_lo), float(lam_hi)),
        ci_95_half_life=(float(hl_lo), float(hl_hi)),
        converged=converged,
        method_used=method_used,
    )
