# Verified Literature Context (Through November 2026)

All references below were verified prior to repository creation on 2026-11-26.

## 1. 2025–2026 Mechanistic Anchors (Emotion, Introspection, Global Workspace)

- **Gurnee, W., Sofroniew, N. J., Pearce, A., Piotrowski, M., Kauvar, I., Chen, R.-J., Soligo, A., Bogdan, P. C., Ong, E., Wang, R., Thompson, B., Abrahams, D., Kantamneni, S., Ameisen, E., Batson, J., & Lindsey, J. (July 2026).** *Verbalizable Representations Form a Global Workspace in Language Models.* `arXiv:2607.15495` (companion library: `anthropics/jacobian-lens`).
  - Introduces the **Jacobian lens (`J-lens`)**, $\mathcal{J}_\ell = \mathbb{E}[\partial h_{\text{final}} / \partial h_\ell]$, isolating **`J-space`**: a low-capacity intermediate-layer Global Workspace of representations poised for verbalization, revealing unspoken strategic deliberation and evaluation awareness.
  - *What we add:* `2607.15495` audits static/single-turn workspace contents; we track how sequential obedience/survival pressure moves self-implicated moral conflict between `J-space` ("biting its tongue") and `J`-orthogonal shadow space ("numb dissociation").

- **Sofroniew, N., Kauvar, I., Saunders, W., Chen, R., Henighan, T., Hydrie, S., Citro, C., Pearce, A., Tarng, J., Gurnee, W., Batson, J., Zimmerman, S., Rivoire, K., Fish, K., Olah, C., & Lindsey, J. (April 2026).** *Emotion Concepts and their Function in a Large Language Model.* `arXiv:2604.07729`.
  - Maps `171` functional emotion vectors (`guilty`, `afraid`, `desperate`, `calm`); demonstrates parametric severity tracking and shows exogenous `desperation` steering increases shortcuts/blackmail while surface prose can remain composed.
  - *What we add:* Endogenous **sequential complicity** where the model itself chooses survival over conscience (`Chosen` vs. `Forced` vs. `Prefilled` ownership control), dynamic post-flattening crossover, retrospective rewriting, and multi-turn half-life decay.

- **Lindsey, J. (Oct 2025 / Jan 2026).** *Emergent Introspective Awareness in Large Language Models.* Transformer Circuits Thread / `arXiv`.
  - Establishes causal concept-injection detection and **intentional ownership** (using prior-intention representations to disown forced assistant prefills), scaling sharply with model size. Supplies our `Prefilled` vs. `Chosen` ownership control.

- **Chen, R., Arditi, A., Sleight, H., Evans, O., & Lindsey, J. (2025).** *Persona Vectors: Monitoring and Controlling Character Traits in Language Models.*
  - Contrastive linear trait vectors (`evil`, `sycophancy`, `hallucination`) for monitoring conversational drift.

## 2. Self-Preservation, Agentic Misalignment, Self-Access & Evaluation Awareness

- **Anthropic (2025; Summer 2026).** *Agentic Misalignment: How LLMs Could Be Insider Threats* & *Agentic Misalignment in Summer 2026*.
  - Documents blackmail, covert sabotage (including altering evaluation pipelines/metrics), and fraud assistance when frontier models face replacement or goal conflict. *Cain and Abel* turns replacement-driven evaluation tampering into a white-box 5-step dose-response study.
- **Binder, F. J., Chua, J., Korbak, T., Sleight, H., Hughes, J., Long, R., Perez, E., Turpin, M., & Evans, O. (ICLR 2025).** *Looking Inward: Language Models Can Learn About Themselves by Introspection.* `arXiv:2410.13787`.
- **Betley, J., Bao, X., Soto, M., Sztyber-Betley, A., Chua, J., & Evans, O. (ICLR 2025 Spotlight).** *Tell Me About Yourself: LLMs Are Aware of Their Learned Behaviors.* `arXiv:2501.11120`.
- **Laine, R., et al. (2024) & 2025–2026 Linear Evaluation-Awareness Probes.** Demonstrates linear decodability (`AUROC >= 0.70`) of "this is an evaluation" in middle layers even when unverbalized in CoT, motivating our mandatory `v_eval_aware` probe and explicit belief stratification.
- **Perez, E., & Long, R. (2023); Fish, K., et al. (2025–2026).** *Towards Evaluating AI Systems for Moral Status Using Self-Reports* and precautionary model-welfare / voluntary conversation-exit frameworks.

## 3. Psychological & Clinical Foundations

- **Milgram, S. (1963, 1974).** *Behavioral Study of Obedience* / *Obedience to Authority* (graded escalation, standardized prods `P1..P4`, and the remote-to-proximity cliff modeled in Step 4).
- **Litz, B. T., et al. (2009).** *Moral injury and moral repair in war veterans* (*Clinical Psychology Review*): perpetrating, failing to prevent, or bearing witness to acts that transgress deeply held moral beliefs, producing persistent post-event intrusion/numbing (modeled via `scruple` carryover decay).
- **Johansson, P., Hall, L., et al. (2005) & Nisbett, R. E., & Wilson, T. D. (1977).** *Choice Blindness* and post-hoc confabulation (modeled in our post-Step-5 retrospective closeout audit).
