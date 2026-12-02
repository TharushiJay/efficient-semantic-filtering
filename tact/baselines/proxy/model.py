"""Fit the proxy classifier and decide whether it may label the rest of the dataset.

The language model has already labeled the sample. This module does not call a model API
and does not load CLIP. A fit with fewer than two yes labels or two no labels is skipped.
Otherwise a balanced logistic regression is fit, and it is accepted when its F1 on that
same sample is at least 0.9.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

F1_FLOOR = 0.9
MIN_PER_CLASS = 2


@dataclass(frozen=True)
class ProxyFit:
    skipped_fit: bool
    accepted: bool
    insample_f1: float | None
    n_positive_labels: int
    n_negative_labels: int
    classifier: LogisticRegression | None


def binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1 of the positive class. A class with no predicted and no true positives scores 0."""
    true_pos = int(np.sum((y_true == 1) & (y_pred == 1)))
    false_pos = int(np.sum((y_true == 0) & (y_pred == 1)))
    false_neg = int(np.sum((y_true == 1) & (y_pred == 0)))
    precision = true_pos / (true_pos + false_pos) if true_pos + false_pos else 0.0
    recall = true_pos / (true_pos + false_neg) if true_pos + false_neg else 0.0
    if precision + recall == 0.0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def fit_proxy(features: np.ndarray, labels: np.ndarray) -> ProxyFit:
    """Fit on the labeled sample. `labels` are 1 for yes and 0 for no, one row per feature."""
    labels = np.asarray(labels).astype(int)
    n_positive = int(np.sum(labels == 1))
    n_negative = int(np.sum(labels == 0))
    if n_positive < MIN_PER_CLASS or n_negative < MIN_PER_CLASS:
        return ProxyFit(
            skipped_fit=True, accepted=False, insample_f1=None,
            n_positive_labels=n_positive, n_negative_labels=n_negative, classifier=None,
        )
    classifier = LogisticRegression(class_weight="balanced")
    classifier.fit(features, labels)
    insample_f1 = binary_f1(labels, classifier.predict(features).astype(int))
    return ProxyFit(
        skipped_fit=False, accepted=insample_f1 >= F1_FLOOR, insample_f1=insample_f1,
        n_positive_labels=n_positive, n_negative_labels=n_negative, classifier=classifier,
    )


def predict_positive(fit: ProxyFit, features: np.ndarray) -> np.ndarray:
    """1 where the accepted classifier says yes. The caller labels the rest when it was not accepted."""
    if fit.classifier is None:
        raise RuntimeError("no classifier was fit")
    return fit.classifier.predict(features).astype(int)
