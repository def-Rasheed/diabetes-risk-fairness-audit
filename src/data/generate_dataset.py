"""Deterministic synthetic hiring data with documented, deliberate bias.

How the bias enters (all of it is visible in this file):
  1. Representation: women and candidates aged 45+ are under-represented.
  2. Label bias: past recruiters shortlisted equally qualified women and 45+
     candidates less often, with an extra penalty for women aged 45+.
  3. Proxy bias: career gaps, referrals and promotions differ by group for
     reasons unrelated to ability, so dropping gender/age does not remove bias.

``audit_true_qualified`` holds the unbiased ground truth. It is never a feature.

CLI: ``python -m src.data.generate_dataset --rows 5000 --seed 42``
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import AGE_LABELS, SEED, SYNTHETIC_CSV, TARGET, TRUE_MERIT, setup_logging

logger = logging.getLogger(__name__)

EDUCATION_LEVELS = ("High School", "Bachelor", "Master", "PhD")
# Log-odds penalties applied to historical decisions only, not to true merit.
BIAS_LOG_ODDS = {"Female": -0.85, "30-44": 0.0, "45+": -0.95, "Female & 45+": -0.35}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _intercept_for_rate(logits: np.ndarray, rate: float) -> float:
    """Bisection: the constant that makes the mean probability equal ``rate``."""
    low, high = -20.0, 20.0
    for _ in range(80):
        mid = (low + high) / 2
        low, high = (low, mid) if _sigmoid(logits + mid).mean() > rate else (mid, high)
    return (low + high) / 2


def generate_dataset(n_rows: int = 5000, seed: int = SEED, positive_rate: float = 0.20) -> pd.DataFrame:
    """Return ``n_rows`` synthetic candidates; the same arguments give the same data."""
    if n_rows < 200:
        raise ValueError("n_rows must be at least 200 to populate every subgroup")
    rng = np.random.default_rng(seed)

    gender = rng.choice(["Male", "Female"], n_rows, p=[0.66, 0.34])
    female = gender == "Female"
    age_draw = rng.random(n_rows)
    # Share under 30, then share under 45, by gender.
    cut_young, cut_mid = np.where(female, 0.40, 0.34), np.where(female, 0.85, 0.80)
    age_idx = (age_draw > cut_young).astype(int) + (age_draw > cut_mid).astype(int)
    age_group = np.array(AGE_LABELS)[age_idx]
    senior = age_idx == 2
    age = rng.integers(np.array([22, 30, 45])[age_idx], np.array([30, 45, 63])[age_idx])

    ability = rng.normal(size=n_rows)  # same distribution in every group
    gap_mean = np.where(female, 9.0, 3.0) + np.where(senior, 4.0, 0.0)
    has_gap = rng.random(n_rows) < np.where(female, 0.50, 0.25)
    career_gap_months = np.where(has_gap, np.rint(rng.gamma(2.0, gap_mean / 2 + 1.5)), 0).clip(0, 60)
    years = ((age - 22) * rng.uniform(0.55, 1.0, n_rows) - career_gap_months / 12).clip(0, 40).round(1)

    skills = (62 + 13 * (0.80 * ability + 0.60 * rng.normal(size=n_rows))).clip(5, 100).round(1)
    prep = (58 + 15 * (0.45 * ability + 0.89 * rng.normal(size=n_rows))).clip(0, 100).round(1)
    edu_latent = 0.45 * ability + rng.normal(size=n_rows)
    edu_idx = np.digitize(edu_latent, [-1.15, 0.65, 1.95])
    tier_latent = 0.35 * ability + rng.normal(size=n_rows) - 0.25 * senior
    university_tier = np.array(["Tier 3", "Tier 2", "Tier 1"])[np.digitize(tier_latent, [-0.1, 1.15])]
    promotions = rng.poisson(0.10 * years * np.exp(0.20 * ability) * np.where(female, 0.70, 1.0))
    certifications = rng.poisson(1.1 * np.exp(0.15 * ability))
    referral = rng.random(n_rows) < 0.26 - 0.11 * female - 0.08 * senior

    # True merit: job-relevant signals only, identical for every group.
    merit = (
        1.15 * (skills - 62) / 13 + 0.45 * (prep - 58) / 15 + 0.35 * (edu_idx - 1)
        + 0.20 * np.log1p(years) + 0.15 * certifications
    )
    qualified = merit >= np.quantile(merit, 0.75)

    # Historical decision: merit plus favoritism, minus the documented penalties.
    logits = (
        1.25 * (merit - merit.mean()) + 0.70 * referral + 0.35 * (university_tier == "Tier 1")
        + 0.12 * promotions - 0.02 * career_gap_months
        + BIAS_LOG_ODDS["Female"] * female + BIAS_LOG_ODDS["45+"] * senior
        + BIAS_LOG_ODDS["Female & 45+"] * (female & senior)
    )
    probability = _sigmoid(logits + _intercept_for_rate(logits, positive_rate))
    shortlisted = rng.random(n_rows) < probability

    frame = pd.DataFrame({
        "candidate_id": [f"C{i:05d}" for i in range(1, n_rows + 1)],
        "gender": gender, "age": age, "age_group": age_group,
        "years_experience": years, "skills_match_score": skills,
        "education_level": np.array(EDUCATION_LEVELS)[edu_idx],
        "university_tier": university_tier, "prior_promotions": promotions,
        "interview_prep_score": prep, "certifications": certifications,
        "career_gap_months": career_gap_months.astype(int),
        "referral": np.where(referral, "Yes", "No"),
        TRUE_MERIT: qualified.astype(int), TARGET: shortlisted.astype(int),
    })
    # Missingness, slightly higher for 45+ (older resumes parse less cleanly).
    frame.loc[rng.random(n_rows) < 0.025, "skills_match_score"] = np.nan
    frame.loc[rng.random(n_rows) < np.where(senior, 0.09, 0.04), "interview_prep_score"] = np.nan
    frame.loc[rng.random(n_rows) < 0.03, "university_tier"] = None
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic hiring dataset.")
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--positive-rate", type=float, default=0.20)
    parser.add_argument("--output", type=Path, default=SYNTHETIC_CSV)
    args = parser.parse_args()
    setup_logging()
    frame = generate_dataset(args.rows, args.seed, args.positive_rate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    logger.info("Wrote %d rows to %s (shortlist rate %.1f%%)", len(frame), args.output, 100 * frame[TARGET].mean())


if __name__ == "__main__":
    main()
