"""Verification metrics and paired crossed-cluster uncertainty."""

import numpy as np


def operating_curve(scores, labels, weights=None):
    """Sweep descending scores, keeping tied scores at the same operating point."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    weights = np.ones(len(scores)) if weights is None else np.asarray(weights, dtype=float)
    if (scores.ndim != 1 or scores.shape != labels.shape or scores.shape != weights.shape
            or not np.isfinite(scores).all() or not np.isfinite(weights).all()
            or not np.isin(labels, [0, 1]).all() or (weights < 0).any()):
        raise ValueError("Expected finite scores, binary labels and nonnegative matching weights.")
    keep = weights > 0
    scores, labels, weights = scores[keep], labels[keep], weights[keep]
    plus, minus = weights * labels, weights * (1 - labels)
    if plus.sum() == 0 or minus.sum() == 0:
        raise ValueError("Both genuine and impostor trials are required.")
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(order) - 1]
    far = np.r_[0, np.cumsum(minus[order])[ends] / minus.sum()]
    tpr = np.r_[0, np.cumsum(plus[order])[ends] / plus.sum()]
    return np.r_[np.inf, sorted_scores[ends]], far, 1 - tpr


def metrics(scores, labels, weights=None):
    thresholds, far, frr = operating_curve(scores, labels, weights)
    gap = far - frr
    hi = np.flatnonzero(gap >= 0)[0]
    lo = hi - 1
    blend = -gap[lo] / (gap[hi] - gap[lo])
    closest = np.abs(gap).argmin()
    if closest == 0:
        closest = 1 + np.abs(gap[1:]).argmin()
    return {
        "eer": float(far[lo] + blend * (far[hi] - far[lo])),
        "auc": float(np.sum(np.diff(far) * (1 - (frr[1:] + frr[:-1]) / 2))),
        "threshold": float(thresholds[closest]),
    }


def rates(scores, labels, threshold):
    operating_curve(scores, labels)
    accept = np.asarray(scores) >= threshold
    genuine = np.asarray(labels, dtype=bool)
    return float(accept[~genuine].mean()), float((~accept[genuine]).mean())


def paired_intervals(scores_by_condition, labels, claims, files, draws, seed):
    """Product multinomial weights for claimed speakers and verification recordings."""
    if draws < 1:
        raise ValueError("At least one bootstrap draw is required.")
    labels = np.asarray(labels)
    if not (len(labels) == len(claims) == len(files)) or not scores_by_condition:
        raise ValueError("Clusters must match the trial vectors and at least one condition is required.")
    for scores in scores_by_condition.values():
        operating_curve(scores, labels)
    _, claim = np.unique(claims, return_inverse=True)
    _, file = np.unique(files, return_inverse=True)
    nc, nf = claim.max() + 1, file.max() + 1
    rng = np.random.default_rng(seed)
    names = list(scores_by_condition)
    values = []
    for _ in range(draws):
        cw = np.bincount(rng.integers(nc, size=nc), minlength=nc)
        fw = np.bincount(rng.integers(nf, size=nf), minlength=nf)
        weights = cw[claim] * fw[file]
        if not (weights[labels == 0].any() and weights[labels == 1].any()):
            continue
        values.append([metrics(scores_by_condition[name], labels, weights)["eer"] for name in names])
    if not values:
        raise ValueError("All bootstrap resamples lack at least one class.")
    matrix = np.asarray(values)
    results = {}
    for index, name in enumerate(names):
        results[name] = {
            "eer_ci": np.percentile(matrix[:, index], [2.5, 97.5]).tolist(),
            "delta_vs_clean_ci": np.percentile(matrix[:, index] - matrix[:, 0], [2.5, 97.5]).tolist(),
            "valid_draws": len(values), "requested_draws": draws,
        }
    return results


def add_noise(waveform, snr_db, seed):
    """Add Gaussian noise at a measured waveform-domain power ratio."""
    waveform = np.asarray(waveform)
    if not waveform.size or not np.isfinite(waveform).all() or not np.isfinite(snr_db):
        raise ValueError("Expected nonempty finite audio and finite SNR.")
    signal = waveform.astype(np.float64)
    power = np.mean(signal ** 2)
    if power <= 1e-15:
        raise ValueError("Requested SNR is undefined for silent or near-silent audio.")
    noise = np.random.default_rng(seed).standard_normal(signal.shape)
    noise *= np.sqrt(power * 10 ** (-snr_db / 10) / np.mean(noise ** 2))
    noisy = (signal + noise).astype(waveform.dtype)
    achieved = 10 * np.log10(power / np.mean((noisy - signal) ** 2))
    return noisy, float(achieved)
