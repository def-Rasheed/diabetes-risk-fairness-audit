"""Central configuration: every path, column name, seed and default lives here."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SYNTHETIC_CSV = ROOT / "data" / "synthetic" / "candidates.csv"
ARTIFACTS_DIR = ROOT / "artifacts"

SEED = 42
TARGET = "shortlisted"
PROTECTED: tuple[str, ...] = ("gender", "age_group")
AGE_LABELS: tuple[str, ...] = ("<30", "30-44", "45+")

# Exists only in the synthetic data: whether the candidate is truly qualified,
# before historical bias was applied. Used to audit, never to train.
TRUE_MERIT = "audit_true_qualified"

# Never model inputs: identifiers, raw age, and anything known only after screening.
NON_FEATURES: frozenset[str] = frozenset(
    {TARGET, TRUE_MERIT, *PROTECTED, "age", "candidate_id", "id", "name", "email"}
)
LEAKAGE_PATTERNS: tuple[str, ...] = (
    "interview_score", "interviewscore", "interview_result", "offer",
    "hired", "hiring", "final_decision", "salary_offered", "start_date",
)

FOUR_FIFTHS = 0.8
MIN_GROUP_SIZE = 30  # smaller groups are reported but excluded from gap metrics

DISCLAIMER = (
    "Academic auditing demo. It uses synthetic or proxy data, is not validated for real "
    "recruitment, and is not legal or hiring advice. Do not use it to make decisions about people."
)


@dataclass(frozen=True)
class AuditConfig:
    """Settings of one benchmark run."""

    seed: int = SEED
    model: str = "logreg"  # or "hgb"
    val_size: float = 0.25
    test_size: float = 0.25
    # Missing a qualified candidate costs five times a wasted interview.
    fn_cost: float = 5.0
    fp_cost: float = 1.0
    fairness_weight: float = 0.5  # winner score: 0 = utility only, 1 = fairness only
    min_impact_ratio: float = FOUR_FIFTHS  # gate for the winner; 0 switches it off
    fairness_lambda: float = 10.0  # penalty strength, in-processing regularizer
    threshold_lambda: float = 1.0  # gap penalty, post-processing optimizer
    threshold_target: str = "equalized_odds"  # or "fnr_parity"
    smote_backend: str = "native"  # or "imblearn"
    smote_k: int = 5


def setup_logging(verbose: bool = False) -> None:
    """Configure console logging for the command-line scripts."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s", datefmt="%H:%M:%S",
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
