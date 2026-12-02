import numpy as np

from baselines.proxy.model import fit_proxy, predict_positive


def test_separable_sample_is_accepted_and_keeps_the_near_positive():
    # Two points on each side of the same split as the plan's four-image sketch.
    # One point per class is below the minimum and is skipped instead of fit.
    fit = fit_proxy(
        np.array([[1.0, 0.0], [0.95, 0.05], [0.0, 1.0], [0.05, 0.95]]),
        np.array([1, 1, 0, 0]),
    )
    assert fit.skipped_fit is False
    assert fit.accepted is True
    assert abs(fit.insample_f1 - 1.0) < 1e-9
    predicted = predict_positive(fit, np.array([[0.9, 0.1], [0.1, 0.9]]))
    sample_yes = {"a": True, "a2": True, "b": False, "b2": False}
    rest_yes = {"c": bool(predicted[0]), "d": bool(predicted[1])}
    kept = [
        image_id for image_id in ("a", "a2", "b", "b2", "c", "d")
        if sample_yes.get(image_id, rest_yes.get(image_id))
    ]
    assert kept == ["a", "a2", "c"]


def test_one_positive_sample_skips_the_fit():
    fit = fit_proxy(np.zeros((4, 2)), np.array([1, 0, 0, 0]))
    assert fit.skipped_fit is True
    assert fit.accepted is False
    assert fit.insample_f1 is None
    assert fit.classifier is None
    assert fit.n_positive_labels == 1
    assert fit.n_negative_labels == 3


def test_overlapping_sample_is_not_accepted():
    fit = fit_proxy(np.zeros((20, 1)), np.array([1] * 10 + [0] * 10))
    assert fit.skipped_fit is False
    assert fit.accepted is False
    assert fit.insample_f1 < 0.9
