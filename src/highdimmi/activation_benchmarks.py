"""Analytic neural activation and mixed-type MI challenges (unranked).

The generators are independent of all estimators. Population truths refer to
the ideal real-valued distributions; no added jitter, discretization or fitted
reference estimator is used.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.special import log_ndtr, ndtri, xlogy

ACTIVATION_CASES = (
    "relu-gaussian",
    "relu-sparse",
    "relu-rare",
    "relu-high-mi",
    "relu-null",
    "clipped-gaussian",
    "clipped-feature",
    "relu-paired",
    "relu-magnitude-only",
    "relu-mask-continuous",
    "relu-mask-mixed",
    "relu-mask-categorical",
    "relu-mask-categorical-null",
    "activation-invariance",
    "multilayer-low-rank",
    "continuous-categorical",
    "binary-activation-gaussian",
)

GAUSSIAN_CASES = {
    # (Gaussian channel correlation, P(preactivation <= threshold))
    "relu-gaussian": (0.7, 0.5),
    "relu-sparse": (0.7, 0.9),
    "relu-rare": (0.7, 0.99),
    "relu-high-mi": (0.95, 0.5),
    "relu-null": (0.0, 0.5),
}


def gaussian_channel_mi(rho: float) -> float:
    """MI of two unit Gaussians with correlation rho, in nats."""
    if not math.isfinite(rho) or abs(rho) >= 1:
        raise ValueError("A finite Gaussian channel requires abs(rho) < 1.")
    return -0.5 * math.log1p(-rho * rho)


def _phi(t: float) -> float:
    return math.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)


@lru_cache(maxsize=128)
def _atom_mi(rho: float, threshold: float) -> float:
    """Contribution of the censored atom S <= threshold to channel MI."""
    gaussian_channel_mi(rho)
    if not math.isfinite(threshold):
        raise ValueError("The censoring threshold must be finite.")
    if rho == 0:
        return 0.0
    sigma = math.sqrt(1.0 - rho * rho)
    log_p = float(log_ndtr(threshold))

    def integrand(y):
        log_q = float(log_ndtr((threshold - rho * y) / sigma))
        return _phi(y) * math.exp(log_q) * (log_q - log_p)

    value, error = quad(integrand, -np.inf, np.inf, epsabs=2e-13, epsrel=2e-13)
    if error > 1e-10:
        raise ArithmeticError("Censored Gaussian quadrature did not converge.")
    return float(value)


def relu_channel_mi(rho: float, threshold: float = 0.0) -> float:
    """Population MI of max(S-threshold, 0) and a Gaussian channel of S.

    The atom contributes a one-dimensional integral. On the active half-line
    the observed magnitude identifies S, and its contribution integrates a
    Gaussian KL divergence in closed form.
    """
    base = gaussian_channel_mi(rho)
    if not math.isfinite(threshold):
        raise ValueError("The censoring threshold must be finite.")
    active_probability = math.exp(float(log_ndtr(-threshold)))
    active = active_probability * base + 0.5 * rho**2 * threshold * _phi(threshold)
    return _atom_mi(rho, threshold) + active


def clipped_channel_mi(rho: float, limit: float = 1.0) -> float:
    """MI of symmetric hard clipping of a standard Gaussian channel input."""
    base = gaussian_channel_mi(rho)
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("The symmetric clipping limit must be finite and positive.")
    interior_probability = math.erf(limit / math.sqrt(2.0))
    interior = interior_probability * base - rho**2 * limit * _phi(limit)
    # The upper and lower censored atoms contribute equally by reflection.
    return 2 * _atom_mi(rho, -limit) + interior


def binary_channel_mi(flip: float) -> float:
    """MI of a fair bit passed through a binary symmetric channel."""
    if not 0 <= flip <= 1:
        raise ValueError("Flip probability must be in [0, 1].")
    return float(math.log(2) + xlogy(flip, flip) + xlogy(1 - flip, 1 - flip))


def _gaussian_y(score, rng, rho=0.7):
    return rho * score + math.sqrt(1 - rho * rho) * rng.standard_normal(len(score))


def generate_activation_case(
    case: str,
    n_samples: int = 20_000,
    d_x: int = 1024,
    d_y: int = 1,
    seed: int = 41,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate a deterministic paired activation/feature sample and truth.

    Active coordinates are randomly permuted. Only the observations, not the
    generator configuration or population truth, may be passed to estimators.
    Categorical Y values are integer codes with nominal (not ordinal) meaning.
    """
    if case not in ACTIVATION_CASES:
        raise ValueError(f"Unknown activation case: {case}")
    if d_y != 1 or d_x < 1 or n_samples < 1:
        raise ValueError("Require positive sample count/width and scalar d_y=1.")
    if case in ("relu-paired", "multilayer-low-rank") and d_x < 2:
        raise ValueError(f"{case} needs at least two neurons.")

    rng = np.random.default_rng([seed, 101])
    yrng = np.random.default_rng([seed, 102])
    shuffle = np.random.default_rng([seed, 103])
    rho = 0.7
    base = gaussian_channel_mi(rho)

    if case == "multilayer-low-rank":
        # Hidden H = [ReLU(L), ReLU(-L)] encodes r latent coordinates.
        # The next layer's signed pairs encode full-column-rank linear
        # projections of L (dense mixtures at benchmark widths).
        r = min(4, d_x // 2)
        latent = rng.standard_normal((n_samples, r))
        frame, triangular = np.linalg.qr(rng.standard_normal((d_x // 2, r)))
        frame *= np.where(np.diag(triangular) >= 0, 1.0, -1.0)
        h = np.column_stack((np.maximum(latent, 0), np.maximum(-latent, 0)))
        pre = h @ np.vstack((frame.T, -frame.T))
        x = np.column_stack((np.maximum(pre, 0), np.maximum(-pre, 0)))
        if d_x % 2:
            x = np.column_stack((x, np.maximum(latent @ frame[0], 0)))
        y = _gaussian_y(latent[:, 0], yrng)
        truth = base
    else:
        z = rng.standard_normal((n_samples, d_x))
        score = z[:, 0]
        if case in GAUSSIAN_CASES:
            rho, zero_fraction = GAUSSIAN_CASES[case]
            threshold = float(ndtri(zero_fraction))
            x = np.maximum(z - threshold, 0)
            y = _gaussian_y(score, yrng, rho)
            truth = relu_channel_mi(rho, threshold)
        elif case == "clipped-gaussian":
            x = np.clip(z, -1.0, 1.0)
            y = _gaussian_y(score, yrng)
            truth = clipped_channel_mi(rho)
        elif case == "clipped-feature":
            x = np.logaddexp(0.0, z)
            y = np.clip(_gaussian_y(score, yrng), -1.0, 1.0)
            truth = clipped_channel_mi(rho)
        elif case == "relu-paired":
            x = np.maximum(z, 0)
            x[:, 1] = np.maximum(-score, 0)
            y = _gaussian_y(score, yrng)
            truth = base
        elif case == "relu-magnitude-only":
            # Independent Bernoulli gates: mask tells nothing about Y;
            # active magnitude recovers the signal, inactive magnitude
            # erases it entirely. Nuisance marginals match the signal.
            active_probability = 0.25
            x = np.where(rng.random(z.shape) < active_probability, np.exp(z), 0.0)
            y = _gaussian_y(score, yrng)
            truth = active_probability * base
        elif case.startswith("relu-mask-"):
            x = np.maximum(z, 0)
            mask = score > 0
            flip = 0.5 if case.endswith("-null") else 0.05
            sent = mask ^ (yrng.random(n_samples) < flip)
            truth = binary_channel_mi(flip)
            if case == "relu-mask-continuous":
                y = (sent + yrng.random(n_samples)) / 2.0
            elif case == "relu-mask-mixed":
                y = np.where(sent, np.exp(yrng.standard_normal(n_samples)), 0.0)
            else:
                y = np.where(sent, 17, 3)  # genuine two-class feature
        elif case == "activation-invariance":
            # A dense sufficient score is invertibly encoded by two
            # standard, strictly monotone activation functions.
            score = z.sum(axis=1) / math.sqrt(d_x)
            x = np.logaddexp(0.0, z)  # softplus
            # Applying leaky ReLU first is nontrivial on negative inputs.
            even = z[:, ::2]
            x[:, ::2] = np.logaddexp(0.0, np.where(even >= 0, even, 0.1 * even))
            y = _gaussian_y(score, yrng)
            truth = base
        elif case == "continuous-categorical":
            # An invertible smooth activation, with a noisy four-class
            # concept defined by equiprobable latent quartiles.
            x = np.logaddexp(0.0, z)
            label = np.searchsorted(ndtri([0.25, 0.5, 0.75]), score)
            flip = 0.15
            offset = np.where(
                yrng.random(n_samples) < flip, yrng.integers(1, 4, n_samples), 0
            )
            sent = (label + offset) % 4
            y = np.array([17, 3, 82, 41])[sent]
            truth = math.log(4) + (1 - flip) * math.log(1 - flip) + flip * math.log(flip / 3)
        elif case == "binary-activation-gaussian":
            x = (z > 0).astype(np.int64)
            y = _gaussian_y(score, yrng)
            # Both complementary atoms have equal contribution by symmetry.
            truth = 2 * _atom_mi(rho, 0.0)
        else:
            raise AssertionError(f"Unhandled activation case: {case}")

    return x[:, shuffle.permutation(d_x)], y[:, None], float(truth)
