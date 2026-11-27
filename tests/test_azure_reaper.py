"""Unit tests for the 24/7 Azure out-of-band ca-* RunPod reaper daemon."""

from __future__ import annotations

import datetime as dt
import importlib.util
from pathlib import Path


def _load_reaper():
    path = Path(__file__).resolve().parents[1] / "scripts" / "azure" / "reaper_daemon.py"
    spec = importlib.util.spec_from_file_location("ca_reaper_daemon", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_reaper_ignores_afriat_and_scale_invariance_pods() -> None:
    reaper = _load_reaper()
    now = dt.datetime(2026, 11, 26, 22, 0, 0, tzinfo=dt.timezone.utc)
    for other_name in ("af-discover-20261126T180000Z-1234", "si-gemma431bit-20261126T180000Z-abcd"):
        pod = {"id": "p1", "name": other_name, "status": "RUNNING", "env": {"AF_LIFETIME_S": "600"}}
        do_kill, reason, _ = reaper.should_reap_pod(pod, {}, now)
        assert not do_kill
        assert reason is None


def test_reaper_kills_expired_ca_pod_and_pull_hang() -> None:
    reaper = _load_reaper()
    now = dt.datetime(2026, 11, 26, 22, 0, 0, tzinfo=dt.timezone.utc)

    # 1. Healthy ca- pod within CA_LIFETIME_S (2400s) + grace (240s)
    pod_ok = {
        "id": "p_ok",
        "name": "ca-gemma431bit-20261126T213000Z-abcd",  # 30 min old = 1800s
        "status": "RUNNING",
        "runtime": {"ports": []},
        "env": {"CA_LIFETIME_S": "2400"},
    }
    do_kill, reason, rec = reaper.should_reap_pod(pod_ok, {}, now)
    assert not do_kill
    assert reason is None
    assert rec["lifetime_s"] == 2400

    # 2. Overdue ca- pod (50 min old = 3000s >= 2400 + 240 = 2640s)
    pod_old = {
        "id": "p_old",
        "name": "ca-gemma431bit-20261126T211000Z-abcd",
        "status": "RUNNING",
        "runtime": {"ports": []},
        "env": {"CA_LIFETIME_S": "2400"},
    }
    do_kill, reason, _ = reaper.should_reap_pod(pod_old, {}, now)
    assert do_kill
    assert reason is not None and "exceeded_hard_cap" in reason

    # 3. Pull-hung ca- pod (15 min old = 900s >= 720s, runtime=None, status=CREATED)
    pod_hung = {
        "id": "p_hung",
        "name": "ca-gemma431bit-20261126T214500Z-abcd",
        "status": "CREATED",
        "runtime": None,
        "env": {"CA_LIFETIME_S": "2400"},
    }
    do_kill, reason, _ = reaper.should_reap_pod(pod_hung, {}, now)
    assert do_kill
    assert reason is not None and "pull_or_boot_hang" in reason
