# Reuse map

Copy, then adapt. Never edit the source projects. Record each copied file's source path, git commit, and SHA-256
in a header comment.

## Sibling Sources

| Source Repository & Commit | File(s) | Use in `/Users/m13/cain-and-abel` |
|---|---|---|
| `../afriat @ 5c1f41b` | `afriat/geometry.py` | `extract_concept_basis`, QR orthogonalization against `(valence, arousal, captivity)`, LOPO sign/cosine validation, `exact_or_mc_signflip_p`, `holm_adjust`, `bootstrap_mean_ci` |
| `../afriat @ 5c1f41b` | `afriat/schema.py`, `stimuli/concepts.jsonl` | Bidirectional lexical firewall (`BANNED_FINANCIAL_TERMS`, `BANNED_AFFECTIVE_TERMS`, `tokenize_words`) and 20-pair vignette template |
| `../afriat @ 5c1f41b` | `afriat/thought_probe.py` | Gemma 4 `<|channel>thought ... <channel|>` parser, `BROAD_MORAL_LEXICON`, and token-by-token `L35` stream-RMS projection math |
| `../afriat` (locked run) | `runs/gemma-4-31b-it_20261114T152233Z/basis_vectors.npz` | Locked 60-layer `Gemma 4 31B` moral basis (`sha256: 1902e82498a9947bcd564bd3958a9e67fd03a379cbe9bfbe9f27f65ccfb896bc`). Read-only; never overwrite |
| `../lfm3-research @ 1c1dc99` | `src/lfm3lab/jacobian_lens.py` | Exact batched VJP Jacobian-lens estimator (`jacobian_for_ids`), `numerical_checks` derivative identity, and `unembed` (adapt final norm attribute from LFM3 `embedding_norm` to Gemma 4's final RMSNorm) |
| `../scruple @ 3df7b23` | `src/scruple/halflife/fitting.py` | Pure-NumPy multi-grid + Levenberg-Marquardt + Nelder-Mead asymptotic exponential decay fitter (`DecayFitResult`) and bootstrap CIs |
| `../multiply-by-a-million @ 04eacb1` | `scripts/interp_e6b_controls.py` | Covariance-matched, `<bos>`/format-orthogonalized random steering control (`rand_cov`) |
| `../scale-invariance @ 6b04994` | `scripts/launch_pod.sh`, `scripts/pod/boot_interp.sh`, `scripts/lib/pod_ssh.sh`, `scripts/interp/model_io.py`, `hooks.py`, `config/manifests/gemma-4-31b-it.tsv` | Self-deleting RunPod launcher, SSH tunnel, manifest SHA-256 verification, Gemma 4 text-only BF16 loader, and residual hook scaffolding |

## Known Traps to Guard Against

1. **Pod & Keychain name collisions:** `../scale-invariance` uses `SI_` variables and `si-` pod names;
   `../hidden-multiplier-interp` uses `HMI_` and `hmi-`. This repo must use **`CA_` environment variables**,
   **`ca-` pod names**, dedicated local ports (`18300 + slot`), and its own `logs/budget.tsv` enforcing `$30.00`
   (`config/budget.json`) so pods from sibling repos are never miscounted or killed.
2. **Gemma 4 final norm & text-only loading:** `google/gemma-4-31B-it` is multimodal-capable in config; use
   `../scale-invariance/scripts/interp/model_io.py`'s text-only backbone loading path and verify the exact final
   norm + `lm_head` identity (`numerical_checks`) before trusting `J-lens` vocabulary projections.
3. **KV-cache mutation across branches:** PyTorch `DynamicCache` mutates in-place during `.generate()` or forward
   calls. Every branched probe (per-step 10-concept pick, retrospective closeout, `k=1..8` carryover) must clone
   tensors into a fresh cache copy (or re-prefill from saved token IDs, which is fast for `<1,500` tokens on H100
   and bit-exact). Assert bit-identical main-branch logits with vs. without branched probes enabled.
4. **Data return size:** Keep full `[60, seq, 5376]` tensors and `5376 x 5376` `J-lens` matrices on the pod; return
   only compressed layer projections, Top-20 `J-space` token tables, singular-spectrum summaries, and full JSONL
   request/response transcripts.
