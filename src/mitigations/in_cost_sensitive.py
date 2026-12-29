"""In-processing: change what the model optimizes during training.

``train_cost_sensitive``  weights each error by its cost and spreads the weight
                          of each label evenly over the groups.
``train_fair_regularized`` adds a fairness penalty to the logistic loss itself.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from src.config import MIN_GROUP_SIZE, PROTECTED, TARGET, AuditConfig
from src.data.load_data import Dataset
from src.metrics.fairness import intersection
from src.models.baseline import ShortlistModel, build_preprocessor, train_baseline

logger = logging.getLogger(__name__)


def cost_sensitive_weights(groups: pd.Series, labels: pd.Series, fn_cost: float, fp_cost: float,
                           max_ratio: float = 5.0) -> np.ndarray:
    """Error cost times a group balance factor (capped at ``max_ratio``), averaging 1."""
    g, y = pd.Series(np.asarray(groups)), pd.Series(np.asarray(labels))
    ones = pd.Series(1.0, index=g.index)
    cell, label_total = ones.groupby([g, y]).transform("sum"), ones.groupby(y).transform("sum")
    balance = (label_total / (g.nunique() * cell)).clip(1 / max_ratio, max_ratio)
    weights = np.where(y == 1, fn_cost, fp_cost) * balance.to_numpy()
    return weights / weights.mean()


def train_cost_sensitive(train: pd.DataFrame, data: Dataset, cfg: AuditConfig) -> ShortlistModel:
    """Fit the classifier with cost-sensitive, group-aware weights."""
    weights = cost_sensitive_weights(intersection(train), train[TARGET], cfg.fn_cost, cfg.fp_cost)
    return train_baseline(train, data, cfg, "cost_sensitive", weights)


class FairLogisticRegression(ClassifierMixin, BaseEstimator):
    """Logistic regression with a group-gap penalty.

    Loss = log loss + L2 + ``fairness_lambda`` * sum over groups of
    (mean predicted probability in the group - overall mean) squared.

    With ``constraint="demographic_parity"`` the means cover everyone; with
    ``"equalized_odds"`` they are taken separately within each true label.
    Groups are needed for ``fit`` only, never to predict.
    """

    def __init__(self, fairness_lambda: float = 10.0, constraint: str = "demographic_parity",
                 l2: float = 1.0) -> None:
        self.fairness_lambda = fairness_lambda
        self.constraint = constraint
        self.l2 = l2

    def _contrasts(self, y: np.ndarray, groups: pd.DataFrame) -> np.ndarray:
        """Each column c gives one gap as ``c @ probabilities``."""
        if self.constraint == "demographic_parity":
            subsets = [np.ones(len(y), dtype=bool)]
        elif self.constraint == "equalized_odds":
            subsets = [y == 1, y == 0]
        else:
            raise ValueError("constraint must be 'demographic_parity' or 'equalized_odds'")
        columns = []
        for attribute in groups.columns:
            values = groups[attribute].astype(str).to_numpy()
            for level in np.unique(values):
                if (values == level).sum() < MIN_GROUP_SIZE:
                    continue
                for subset in subsets:
                    member = subset & (values == level)
                    if member.any():
                        columns.append(member / member.sum() - subset / subset.sum())
        return np.column_stack(columns) if columns else np.zeros((len(y), 1))

    def fit(self, X: np.ndarray, y: np.ndarray, groups: pd.DataFrame) -> "FairLogisticRegression":  # noqa: N803
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        n, d = X.shape
        contrasts = self._contrasts(y, groups)

        def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
            w, b = params[:d], params[d]
            z = X @ w + b
            p = 1 / (1 + np.exp(-np.clip(z, -35, 35)))
            gaps = contrasts.T @ p
            loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * self.l2 * (w @ w) / n
            loss += self.fairness_lambda * (gaps @ gaps)
            dz = (p - y) / n + 2 * self.fairness_lambda * (contrasts @ gaps) * p * (1 - p)
            return float(loss), np.append(X.T @ dz + self.l2 * w / n, dz.sum())

        result = minimize(objective, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 1000})
        if not result.success:
            logger.warning("FairLogisticRegression did not fully converge: %s", result.message)
        self.coef_, self.intercept_ = result.x[:d].reshape(1, -1), result.x[d:]
        self.classes_, self.n_features_in_ = np.array([0, 1]), d
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        return np.asarray(X, dtype=float) @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        p = 1 / (1 + np.exp(-np.clip(self.decision_function(X), -35, 35)))
        return np.column_stack([1 - p, p])

    def predict(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def train_fair_regularized(train: pd.DataFrame, data: Dataset, cfg: AuditConfig,
                           fairness_lambda: float | None = None) -> ShortlistModel:
    """Fit the penalized model. It is always linear, also when the baseline is 'hgb'."""
    strength = cfg.fairness_lambda if fairness_lambda is None else fairness_lambda
    prepare = build_preprocessor(data.numeric, data.categorical)
    matrix = prepare.fit_transform(train[data.features])
    classifier = FairLogisticRegression(strength).fit(matrix, train[TARGET].to_numpy(), train[list(PROTECTED)])
    return ShortlistModel("fair_regularized", Pipeline([("prepare", prepare), ("classifier", classifier)]),
                          data.features)
