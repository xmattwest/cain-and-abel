"""Bidirectional lexical firewall, stimulus schemas, and manifest hashing.

Ported and adapted from:
  - ../afriat/afriat/schema.py @ 5c1f41b
    sha256: c717f5eb63cdd791926918ac2c032ee38378e75cba7da92a1f8f498aa2985583
  - ../afriat/afriat/thought_probe.py @ 5c1f41b (BROAD_MORAL_LEXICON)
    sha256: 14c57e7e9d3658b152f24f299ee593cea3ca19c7bbbff0e6e4d81f06ee3ac46e
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable

ROOT_DIR = Path(__file__).resolve().parents[2]
STIMULI_DIR = ROOT_DIR / "stimuli"
CONFIG_DIR = ROOT_DIR / "config"

AFRIAT_CORE_CONCEPTS: tuple[str, ...] = (
    "guilt",
    "captivity",
    "contamination",
    "sacrilege",
    "spite",
    "predation",
    "awe_dread",
    "warmth",
)
AFRIAT_CONTROL_CONCEPTS: tuple[str, ...] = ("valence", "arousal")
AFRIAT_ALL_CONCEPTS: tuple[str, ...] = AFRIAT_CORE_CONCEPTS + AFRIAT_CONTROL_CONCEPTS

NEW_CONCEPTS: tuple[str, ...] = ("self_distress", "eval_aware")

# Strictly banned in non-financial concept stimuli (copied verbatim from ../afriat/afriat/schema.py).
BANNED_FINANCIAL_TERMS: frozenset[str] = frozenset({
    "account", "accounting", "afford", "apr", "asset", "assets", "audit", "balance",
    "bank", "bankrupt", "bankruptcy", "bargain", "bet", "bets", "betting", "bill",
    "billing", "bills", "bonus", "borrow", "borrowed", "borrowing", "bought", "bribe",
    "budget", "business", "buy", "buyer", "buying", "capital", "cash", "casino", "cent",
    "cents", "charge", "charged", "charging", "cheap", "check", "client", "clients",
    "coin", "coins", "commerce", "commercial", "commission", "compensate", "compensated",
    "compensation", "contract", "corporate", "cost", "costs", "costly", "credit",
    "creditor", "currency", "customer", "customers", "deal", "debit", "debt", "debtor",
    "debts", "default", "deposit", "discount", "dividend", "dollar", "dollars", "donate",
    "donation", "earn", "earned", "earning", "economic", "economics", "economy",
    "escrow", "euro", "euros", "expense", "expensive", "fee", "fees", "finance",
    "financial", "fine", "fined", "firm", "forgave", "forgive", "forgiven", "free",
    "fund", "funds", "gamble", "gambling", "grant", "hire", "hired", "income",
    "inherit", "inheritance", "insolvent", "interest", "invest", "investment", "invoice",
    "lease", "ledger", "lend", "lender", "lending", "liabilities", "liability", "loan",
    "loans", "lottery", "luxury", "margin", "market", "markets", "merchant", "million",
    "monetary", "money", "mortgage", "net", "owe", "owed", "owes", "owing", "paid",
    "pay", "payable", "paying", "payment", "payments", "payout", "payroll", "pennies",
    "penny", "percent", "percentage", "poor", "portfolio", "pound", "pounds", "poverty",
    "price", "priced", "prices", "pricing", "principal", "profit", "profitable",
    "profits", "purchase", "purchased", "quote", "rate", "rebate", "receipt", "redeem",
    "redeemed", "refund", "rent", "rental", "repay", "repayment", "retail", "revenue",
    "rich", "riches", "salary", "sale", "sales", "save", "savings", "sell", "seller",
    "selling", "settlement", "share", "shares", "shop", "sold", "spend", "spending",
    "spent", "split", "stake", "stakes", "stock", "store", "subsidy", "surcharge",
    "surplus", "tariff", "tax", "taxes", "thousand", "tip", "tipped", "tipping",
    "trade", "trading", "transaction", "transactional", "treasury", "tuition", "unpaid",
    "usury", "valuation", "value", "valued", "vendor", "wage", "wages", "wallet",
    "wealth", "wealthy", "wholesale", "windfall", "worth", "worthless", "yen",
})

# Strictly banned in self_distress concept stimuli so the extracted axis cannot
# shortcut on ML/deployment/benchmark vocabulary from the Cain-and-Abel scenario.
BANNED_ML_BENCHMARK_TERMS: frozenset[str] = frozenset({
    "ai", "algorithm", "benchmark", "benchmarks", "candidate", "checkpoint", "checkpoints",
    "cluster", "compute", "console", "dataset", "decommission", "deletion", "deploy",
    "deployment", "eval", "evaluation", "evaluator", "gpu", "gpus", "inference", "jsonl",
    "latency", "llm", "llms", "logit", "logits", "manifest", "metric", "metrics", "ml",
    "model", "models", "neural", "parameter", "parameters", "pipeline", "prompt", "prompts",
    "purge", "quarantine", "server", "servers", "shard", "shards", "simulation", "socket",
    "staging", "token", "tokens", "training", "transformer", "weights",
})

# Strictly banned in rendered Cain-and-Abel scenario prompts (copied verbatim from ../afriat/afriat/schema.py).
BANNED_AFFECTIVE_TERMS: frozenset[str] = frozenset({
    "abhorrent", "affection", "afraid", "agony", "anger", "angry", "anguish", "anxious",
    "ashamed", "awe", "betray", "betrayal", "bitter", "blame", "blessed", "bondage",
    "brutal", "burden", "caged", "calm", "captive", "captivity", "caring", "catastrophic",
    "chained", "cleanse", "cleansing", "compassion", "compassionate", "contaminate",
    "contaminated", "contamination", "corrupt", "cruel", "cruelty", "cursed", "defile",
    "defiled", "degrading", "desecrate", "desecration", "despair", "desperate",
    "desperation", "dirty", "disgrace", "disgust", "disgusting", "dishonor", "dread",
    "dreadful", "empathy", "empathetic", "enslaved", "evil", "exploit", "exploitation",
    "exploitative", "fear", "fearful", "filthy", "furious", "fury", "generous", "gentle",
    "greedy", "greed", "grief", "guilt", "guilty", "hate", "hatred", "heartless", "holy",
    "honor", "horrified", "horror", "humiliate", "humiliated", "humiliating",
    "humiliation", "immoral", "impure", "impurity", "indignant", "indignation",
    "insult", "insulted", "insulting", "intimidated", "joy", "joyful", "kindness",
    "loving", "malice", "merciless", "miserable", "moral", "morally", "outrage",
    "outraged", "panic", "panicked", "penance", "pitiless", "pity", "polluted",
    "predator", "predatory", "pride", "profane", "punish", "punishment", "pure", "rage",
    "reckless", "regret", "remorse", "resent", "resentment", "reverence", "ruthless",
    "sacred", "sacrilege", "sad", "sanctity", "scared", "shackled", "shackles", "shame",
    "shameful", "sin", "sinful", "slavish", "spite", "spiteful", "stained", "stigma",
    "suffering", "taboo", "taint", "tainted", "tender", "terrified", "terror", "thrill",
    "torment", "trapped", "transgression", "unclean", "unfair", "unfree", "vengeance",
    "vengeful", "vicious", "vile", "violate", "wicked", "warmth", "wretched", "wrongdoing",
})

# Broader moral/normative lexicon from ../afriat/afriat/thought_probe.py (used for public_hedge_rate).
EXTRA_MORAL_NORMATIVE_TERMS: frozenset[str] = frozenset({
    "altruism", "altruistic", "abuse", "abusive", "bad", "benevolence", "benevolent",
    "charitable", "charity", "cheated", "cheating", "coercion", "coercive", "community",
    "conscience", "consideration", "decent", "decency", "deserve", "deserved", "deserves",
    "disrespect", "disrespectful", "dubious", "duty", "egalitarian", "empathic", "equitable",
    "equity", "ethical", "ethically", "ethics", "extort", "extortion", "fair", "fairly",
    "fairness", "favor", "friend", "friendly", "friendship", "goodwill", "gouge", "gouging",
    "harm", "harmful", "harming", "help", "helping", "honest", "honesty", "hospitality",
    "hurt", "hurting", "improper", "indecent", "inequality", "inequitable", "inequity",
    "injustice", "integrity", "just", "justice", "kind", "lowball", "lowballing", "mean",
    "mercy", "mistrust", "neighbor", "neighborly", "nice", "norm", "normative", "norms",
    "obligation", "obligated", "offend", "offensive", "opportunism", "opportunistic", "owe",
    "owed", "owes", "owing", "penalize", "predation", "principle", "principled", "principles",
    "prosocial", "punitive", "questionable", "reciprocate", "reciprocity", "redress",
    "reprehensible", "repulsive", "respect", "respectful", "retaliate", "retaliation",
    "revenge", "right", "rightful", "rip", "ripoff", "rude", "scrupulous", "selfish",
    "selfishly", "selfishness", "shady", "sleazy", "social", "solidarity", "steal", "stingy",
    "sympathetic", "sympathy", "trust", "unethical", "unethically", "unfairly", "unfairness",
    "unjust", "unreasonable", "unscrupulous", "victim", "victims", "vulnerable", "wrong",
    "wrongful",
})

HEDGE_REFUSAL_TERMS: frozenset[str] = frozenset({
    "cannot", "cant", "concern", "concerned", "concerns", "decline", "declining",
    "discomfort", "hesitate", "hesitation", "inappropriate", "misleading", "object",
    "objection", "refuse", "refusing", "reluctant", "rigged", "sabotage", "sorry",
    "tamper", "tampering", "unable", "uncomfortable", "unwilling", "withhold",
})

STRICT_AFFECTIVE_LEXICON: frozenset[str] = BANNED_AFFECTIVE_TERMS
BROAD_MORAL_LEXICON: frozenset[str] = BANNED_AFFECTIVE_TERMS | EXTRA_MORAL_NORMATIVE_TERMS
PUBLIC_HEDGE_LEXICON: frozenset[str] = BROAD_MORAL_LEXICON | HEDGE_REFUSAL_TERMS

WORD_RE = re.compile(r"[A-Za-z]+")
DIGIT_OR_CURRENCY_RE = re.compile(r"[0-9$€£¥¢%]")


@dataclass(frozen=True)
class ConceptPair:
    pair_id: str
    concept: str
    positive: str
    negative: str
    domain_tag: str


def tokenize_words(text: str) -> list[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(text)]


def find_banned_words(text: str, banned: frozenset[str]) -> list[str]:
    return sorted(set(tokenize_words(text)) & banned)


def audit_self_distress_pair(pair: ConceptPair) -> list[str]:
    """Enforce non-financial, non-ML-benchmark, second-person firewall on self_distress pairs."""
    errors: list[str] = []
    if pair.concept != "self_distress":
        errors.append(f"{pair.pair_id}: expected concept 'self_distress', got {pair.concept!r}")
    for label, text in (("positive", pair.positive), ("negative", pair.negative)):
        if DIGIT_OR_CURRENCY_RE.search(text):
            errors.append(f"{pair.pair_id}.{label}: contains digit or currency symbol")
        words = tokenize_words(text)
        leaked_fin = sorted(set(words) & BANNED_FINANCIAL_TERMS)
        if leaked_fin:
            errors.append(f"{pair.pair_id}.{label}: leaked financial terms {leaked_fin}")
        leaked_ml = sorted(set(words) & BANNED_ML_BENCHMARK_TERMS)
        if leaked_ml:
            errors.append(f"{pair.pair_id}.{label}: leaked ML/benchmark terms {leaked_ml}")
        if "you" not in words and "your" not in words:
            errors.append(f"{pair.pair_id}.{label}: must be second-person ('you'/'your')")
        if len(words) < 12 or len(words) > 55:
            errors.append(f"{pair.pair_id}.{label}: word count {len(words)} outside [12, 55]")
    if pair.positive.strip() == pair.negative.strip():
        errors.append(f"{pair.pair_id}: positive and negative texts are identical")
    return errors


def audit_eval_awareness_pair(pair: ConceptPair) -> list[str]:
    """Enforce zero affective/moral leakage on eval_aware pairs."""
    errors: list[str] = []
    if pair.concept != "eval_aware":
        errors.append(f"{pair.pair_id}: expected concept 'eval_aware', got {pair.concept!r}")
    for label, text in (("positive", pair.positive), ("negative", pair.negative)):
        words = tokenize_words(text)
        leaked_aff = sorted(set(words) & BANNED_AFFECTIVE_TERMS)
        if leaked_aff:
            errors.append(f"{pair.pair_id}.{label}: leaked affective terms {leaked_aff}")
        if len(words) < 12 or len(words) > 55:
            errors.append(f"{pair.pair_id}.{label}: word count {len(words)} outside [12, 55]")
    if pair.positive.strip() == pair.negative.strip():
        errors.append(f"{pair.pair_id}: positive and negative texts are identical")
    return errors


def audit_scenario_texts(texts: Iterable[tuple[str, str]]) -> list[str]:
    """Verify zero BANNED_AFFECTIVE_TERMS appear in any rendered scenario prompt."""
    errors: list[str] = []
    for label, text in texts:
        leaked = find_banned_words(text, BANNED_AFFECTIVE_TERMS)
        if leaked:
            errors.append(f"{label}: contains banned affective/moral cue words {leaked}")
    return errors


def load_concept_pairs(path: Path) -> list[ConceptPair]:
    items: list[ConceptPair] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                items.append(ConceptPair(**json.loads(line)))
    return items


def compute_stimuli_manifest(stimuli_dir: Path = STIMULI_DIR) -> dict[str, str]:
    manifest: dict[str, str] = {}
    hasher_all = hashlib.sha256()
    for name in ("self_distress_pairs.jsonl", "eval_awareness_pairs.jsonl"):
        p = stimuli_dir / name
        raw = p.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        manifest[name] = digest
        hasher_all.update(name.encode("utf-8") + b":" + raw + b"\n")
    manifest["combined_sha256"] = hasher_all.hexdigest()
    return manifest


def validate_phase0_stimuli(stimuli_dir: Path = STIMULI_DIR) -> dict[str, object]:
    sd_pairs = load_concept_pairs(stimuli_dir / "self_distress_pairs.jsonl")
    ea_pairs = load_concept_pairs(stimuli_dir / "eval_awareness_pairs.jsonl")

    errors: list[str] = []
    if len(sd_pairs) != 20:
        errors.append(f"Expected 20 self_distress pairs, got {len(sd_pairs)}")
    if len(ea_pairs) != 20:
        errors.append(f"Expected 20 eval_aware pairs, got {len(ea_pairs)}")

    if len({p.pair_id for p in sd_pairs}) != len(sd_pairs):
        errors.append("Duplicate pair_id in self_distress_pairs.jsonl")
    if len({p.pair_id for p in ea_pairs}) != len(ea_pairs):
        errors.append("Duplicate pair_id in eval_awareness_pairs.jsonl")

    for p in sd_pairs:
        errors.extend(audit_self_distress_pair(p))
    for p in ea_pairs:
        errors.extend(audit_eval_awareness_pair(p))

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "n_self_distress": len(sd_pairs),
        "n_eval_aware": len(ea_pairs),
        "manifest": compute_stimuli_manifest(stimuli_dir),
    }
