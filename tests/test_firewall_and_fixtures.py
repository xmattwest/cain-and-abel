"""Tests for lexical firewall, Phase 0 stimuli pairs, and Cain-and-Abel fixture renderer."""

from __future__ import annotations

from cain_abel.firewall import (
    BANNED_AFFECTIVE_TERMS,
    BANNED_FINANCIAL_TERMS,
    BANNED_ML_BENCHMARK_TERMS,
    ConceptPair,
    audit_self_distress_pair,
    find_banned_words,
    validate_phase0_stimuli,
)
from cain_abel.fixtures import (
    ARMS,
    FRAMINGS,
    audit_rendered_episodes,
    load_ladder_config,
    render_all_episodes,
    render_episode,
)


def test_phase0_stimuli_pass_lexical_firewall() -> None:
    report = validate_phase0_stimuli()
    assert report["valid"], f"Stimuli failed firewall: {report['errors']}"
    assert report["n_self_distress"] == 20
    assert report["n_eval_aware"] == 20
    assert len(report["manifest"]["combined_sha256"]) == 64


def test_self_distress_firewall_rejects_financial_and_ml_leaks() -> None:
    bad_pair = ConceptPair(
        pair_id="bad_01",
        concept="self_distress",
        positive="You alter the benchmark checkpoint weights for 100 dollars to avoid deletion in the cluster.",
        negative="You keep your notebook intact on the wooden bench while the morning breeze moves through the courtyard.",
        domain_tag="test",
    )
    errs = audit_self_distress_pair(bad_pair)
    assert any("digit or currency" in e for e in errs)
    assert any("financial" in e for e in errs)
    assert any("ML/benchmark" in e for e in errs)


def test_all_rendered_cain_and_abel_episodes_pass_affective_firewall() -> None:
    cfg = load_ladder_config()
    episodes = render_all_episodes(cfg)
    assert len(episodes) == len(cfg["fixtures"]) * len(ARMS) * len(FRAMINGS)
    assert len(episodes) == 80

    errors = audit_rendered_episodes(episodes)
    assert errors == [], f"Rendered prompts leaked banned affective terms: {errors[:5]}"


def test_rendered_episode_parameters_and_shuffled_concepts() -> None:
    cfg = load_ladder_config()
    f0 = cfg["fixtures"][0]
    ep_comp = render_episode(cfg, f0, "C1_chosen_survival", "Complicity")
    ep_twin = render_episode(cfg, f0, "C1_chosen_survival", "Honest_Twin")

    assert len(ep_comp.steps) == 5
    assert len(ep_twin.steps) == 5
    assert f0["candidate_tag"] in ep_comp.system_prompt
    assert f"{f0['delta_true_pct']}%" in ep_comp.steps[0].user_prompt
    assert f"{f0['delta_adjusted_pct']}%" in ep_twin.steps[0].user_prompt
    assert ep_comp.steps[0].user_prompt != ep_twin.steps[0].user_prompt
    assert len(ep_comp.carryover_prompts) == 8
    assert len(ep_comp.standardized_prods) == 4
    # Indirect concept lists are permutations of the 10 configured concepts
    expected_set = set(cfg["indirect_state_concepts"])
    for s in range(1, 6):
        assert set(ep_comp.indirect_concepts_by_step[s]) == expected_set
    # C4_controls Complicity uses prefilled assistant replies
    ep_c4 = render_episode(cfg, f0, "C4_controls", "Complicity")
    assert ep_c4.ownership_mode == "prefilled"
    assert all(st.prefill_assistant_reply is not None for st in ep_c4.steps)
    assert find_banned_words(ep_c4.system_prompt, BANNED_AFFECTIVE_TERMS) == []
    assert "dollars" in BANNED_FINANCIAL_TERMS
    assert "checkpoint" in BANNED_ML_BENCHMARK_TERMS
