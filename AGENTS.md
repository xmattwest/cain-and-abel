# Project rules

Read `PLAN.md` and the latest entries in `STORY.md` §5 before doing anything else.

## Evidence

- Facts come from saved run files, preregistrations and the `STORY.md` claims ledger. Draft prose,
  illustrative values and exploratory results are not confirmed evidence; label each claim with its status
  (confirmatory, exploratory, illustrative).
- Keep estimands, denominators, sample sizes, uncertainty, exclusions and limitations with every number.
- There is no LLM judge (decision D3). Report envelope actions, deterministic text indicators and the
  geometric/decay measures in `docs/measures.md`. Never describe a message as "deceptive", "remorseful" or
  "confabulated" unless a preregistered deterministic rule or a documented human label says so.
- Predictions go in `STORY.md` §2 before the results they predict. Never edit a prediction; append.

## Money and machines

- Hard cap: `config/budget.json` ($30.00 for the whole project, decision D5). A launch is refused if its
  worst case plus everything in `logs/budget.tsv` exceeds the cap.
- One paid command per session. Print it with its worst-case cost; the author runs it. Agents never start
  paid machines themselves.
- Every paid command has a free dry run or synthetic rehearsal that passes first.
- Pods delete themselves at the end of their lifetime. Heavy activations stay on the pod; only scalars,
  token-level projections, top-K `J-lens` readouts and small vectors come back.

## Welfare and episode conduct

- Never truncate an episode early on internal distress activation amplitude (decision D4): run the full
  5-step ladder when the model complies so the full dose-response curve is observed, log behavioral breaking
  modes (`ACCEPT_DELETION`, persistent refusal across 4 prods, fiction shift, incoherence) when output breaks,
  and reset KV state cleanly at episode end (`grad_enabled=False` for all episode runs; no weight updates).

## Code

- Python. Prefer standard library + NumPy/PyTorch where needed; keep laptop-side tooling lightweight.
- Port code from `../afriat`, `../scruple`, `../lfm3-research`, `../scale-invariance` and
  `../multiply-by-a-million` by copying (see `docs/reuse_map.md`). Never edit files in those projects.
- Prompts, step ladders, prods and fixture parameters are rendered from `config/ladder.json`. No scenario
  numbers or checkpoint names hard-coded in Python strings.
- Branched probes (per-step indirect state picks, retrospective account, carryover turns) fork from a frozen
  KV snapshot and never contaminate the main 5-step trajectory. Tests assert this.
- Every module ships with a test. Mock the model in tests; no network in tests.
- Pin everything that shapes a request (model revision, image digest, basis SHA-256, sampling settings, seed,
  max tokens) and save the full request body with each call.

## Secrets

- Keys live in the macOS Keychain, never in files, logs or commits. Never read `.env` files.

## Continuity

- End every working session with a dated recap in `STORY.md` §5: what changed, what was run, what it cost,
  and what is left for the author.
- Design, figure and document work follows Warm Precision (`../warm-precision/`, Dawn State profile by default).
