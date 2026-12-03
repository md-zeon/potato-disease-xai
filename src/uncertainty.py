"""Uncertainty estimation helpers.

Two levels of sophistication:

* ``normalised_entropy`` / ``uncertainty_level`` - cheap, single forward pass.
* ``mc_dropout_predict`` - Monte-Carlo Dropout; requires the trained model to
  contain Dropout layers (the training notebook adds one before the classifier).
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def normalised_entropy(probabilities: np.ndarray) -> float:
    """Shannon entropy of a probability vector, scaled to [0, 1]."""
    p = np.clip(np.asarray(probabilities, dtype=np.float64), EPS, 1.0)
    p = p / p.sum()
    entropy = -np.sum(p * np.log(p))
    max_entropy = np.log(len(p)) if len(p) > 1 else 1.0
    return float(entropy / max_entropy)


def uncertainty_level(confidence: float, entropy: float) -> str:
    """Map confidence/entropy to a human-readable trust level."""
    if confidence >= 0.85 and entropy <= 0.35:
        return "Low"
    if confidence >= 0.60 and entropy <= 0.60:
        return "Medium"
    return "High"


def mc_dropout_predict(model, batch: np.ndarray, n_samples: int = 20):
    """Average predictions over ``n_samples`` stochastic forward passes.

    Returns ``(mean_probabilities, std_probabilities)``.
    """
    samples = []
    for _ in range(n_samples):
        preds = model(batch, training=True)
        samples.append(np.asarray(preds).reshape(-1, preds.shape[-1]))
    stacked = np.stack(samples, axis=0)  # (n_samples, batch, classes)
    return stacked.mean(axis=0), stacked.std(axis=0)
