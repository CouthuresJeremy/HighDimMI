"""Difference of Entropies (DoE) cross-fitted heteroscedastic neural MI estimator.

Implements the Difference of Entropies estimator (McAllester & Stratos, AISTATS 2020):

    I_DoE(X; Y) = h_hat(Y) - h_hat(Y | X)
                = E_te[ log q_theta(Y | X) - log q_phi(Y) ]

Within each cross-fitting fold:
1. Map X and Y to rank normal scores on the training fold and apply linear CDF
   interpolation on held-out rows (with uniform tie-spreading for discrete Y).
2. Fit a marginal Gaussian model q_phi(Y) on the training fold and whiten Y via
   its Cholesky factor so the marginal reference is N(0, I_{d_y}).
3. Fit a regularized residual-MLP heteroscedastic Gaussian conditional density
   q_theta(Y_tilde | X) = N(mu_theta(X), diag(sigma_theta(X)^2)) using AdamW
   and early stopping on an inner validation split.
4. Report the held-out log-density gain averaged across 4 folds.

Supports both Vector-Scalar and Vector-Vector inputs.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import ndtri


def _as_2d_float(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[1] == 0:
        raise ValueError(f"{name} must be a 1-D or 2-D array with at least one feature.")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must contain only finite real values.")
    return a


def _spread_ties_columns(a: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.empty_like(a, dtype=np.float64)
    n = len(a)
    for j in range(a.shape[1]):
        col = a[:, j]
        uniq, inv = np.unique(col, return_inverse=True)
        if len(uniq) == n:
            out[:, j] = col
        else:
            out[:, j] = inv.astype(np.float64) + rng.random(n)
    return out


def _column_normal_scores_f32(a: np.ndarray) -> np.ndarray:
    """Columnwise normal scores of X computed once (marginal-only, no Y leakage)."""
    n, d = a.shape
    out = np.empty((n, d), dtype=np.float32)
    z_grid = ndtri((np.arange(n, dtype=np.float64) + 0.5) / n).astype(np.float32)
    for j in range(d):
        col = a[:, j]
        order = np.argsort(col, kind="stable")
        s = col[order]
        is_new = np.empty(n, dtype=bool)
        is_new[0] = True
        is_new[1:] = s[1:] != s[:-1]
        if is_new.all():
            out[order, j] = z_grid
        else:
            starts = np.flatnonzero(is_new)
            ends = np.r_[starts[1:], n]
            mid_u = (0.5 * (starts + ends - 1) + 0.5) / n
            out[order, j] = np.repeat(ndtri(mid_u).astype(np.float32), ends - starts)
    return out


def _fit_apply_rank_normal_f32(
    train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Training rank normal scores + linear CDF interpolation on held-out rows."""
    n_tr, d = train.shape
    n_te = len(test)
    z_tr = np.empty((n_tr, d), dtype=np.float32)
    z_te = np.empty((n_te, d), dtype=np.float32)
    u_grid = (np.arange(n_tr, dtype=np.float64) + 0.5) / n_tr
    z_grid = ndtri(u_grid).astype(np.float32)
    u_lo = 0.5 / (n_tr + 1.0)
    u_hi = 1.0 - u_lo

    for j in range(d):
        col_tr = train[:, j]
        order = np.argsort(col_tr, kind="stable")
        s_tr = col_tr[order]
        is_new = np.empty(n_tr, dtype=bool)
        is_new[0] = True
        is_new[1:] = s_tr[1:] != s_tr[:-1]
        if is_new.all():
            z_tr[order, j] = z_grid
            u_te = np.interp(test[:, j], s_tr, u_grid)
        else:
            starts = np.flatnonzero(is_new)
            ends = np.r_[starts[1:], n_tr]
            mid_u = (0.5 * (starts + ends - 1) + 0.5) / n_tr
            z_tr[order, j] = np.repeat(ndtri(mid_u).astype(np.float32), ends - starts)
            u_te = np.interp(test[:, j], s_tr[starts], mid_u)
        z_te[:, j] = ndtri(np.clip(u_te, u_lo, u_hi)).astype(np.float32)
    return z_tr, z_te


def _whiten_y(y_tr: np.ndarray, y_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Whiten Y on the training fold so the marginal Gaussian reference is N(0, I)."""
    y_tr64 = y_tr.astype(np.float64)
    y_te64 = y_te.astype(np.float64)
    mu = y_tr64.mean(axis=0, keepdims=True)
    yc_tr = y_tr64 - mu
    yc_te = y_te64 - mu
    dy = yc_tr.shape[1]
    cov = (yc_tr.T @ yc_tr) / len(yc_tr)
    cov.flat[:: dy + 1] += 1e-4
    chol = cholesky(cov, lower=True)
    w_tr = solve_triangular(chol, yc_tr.T, lower=True).T.astype(np.float32)
    w_te = solve_triangular(chol, yc_te.T, lower=True).T.astype(np.float32)
    return w_tr, w_te


def _forward(
    x: np.ndarray, params: list[np.ndarray], dy: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    w1, b1, w2, b2, wl = params
    h = np.tanh(x @ w1 + b1)
    out = h @ w2 + x @ wl + b2
    mu = out[:, :dy]
    raw_s = out[:, dy:]
    t_s = np.tanh(raw_s * np.float32(0.25))
    log_sigma = np.float32(4.0) * t_s  # smooth bound in (-4, 4)
    return h, mu, log_sigma, t_s


def _eval_gain(x: np.ndarray, y_w: np.ndarray, params: list[np.ndarray]) -> float:
    """Average log-density gain: E[log q_theta(y_w | x) - log N(y_w; 0, I)]."""
    dy = y_w.shape[1]
    _, mu, log_sigma, _ = _forward(x, params, dy)
    inv_var = np.exp((-2.0 * log_sigma).astype(np.float64))
    diff = (y_w - mu).astype(np.float64)
    cond_nll = log_sigma.astype(np.float64) + 0.5 * (diff * diff) * inv_var
    marg_nll = 0.5 * (y_w.astype(np.float64) ** 2)
    return float(np.mean(np.sum(marg_nll - cond_nll, axis=1)))


def _train_doe_fold(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden: int,
    epochs: int,
    batch_size: int,
    lr: float,
    wd_x: float,
    patience: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    dx, dy = x_fit.shape[1], y_fit.shape[1]
    out_dim = 2 * dy
    w1 = (rng.standard_normal((dx, hidden)) / np.sqrt(dx)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    # Small non-zero output weights break symmetry so the hidden layer receives
    # non-zero gradients from step 1, while zero_params preserves the exact
    # marginal baseline (gain = 0) for null calibration.
    w2 = (rng.standard_normal((hidden, out_dim)) * (0.05 / np.sqrt(hidden))).astype(np.float32)
    b2 = np.zeros(out_dim, dtype=np.float32)
    wl = np.zeros((dx, out_dim), dtype=np.float32)

    params = [w1, b1, w2, b2, wl]
    wds = [wd_x, 0.0, 0.01, 0.0, wd_x]
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]

    # Epoch-0 zero-output checkpoint gives exact 0 gain (conditional == marginal)
    zero_params = [p.copy() for p in params]
    zero_params[2].fill(0.0)
    zero_params[4].fill(0.0)
    best_params = zero_params
    best_val = 0.0
    wait = 0
    warmup_epochs = 5

    n_fit = len(x_fit)
    b_train = min(batch_size, n_fit)
    step = 0

    for epoch in range(epochs):
        cur_lr = lr * 0.5 * (1.0 + np.cos(np.pi * epoch / max(epochs, 1)))
        order = rng.permutation(n_fit)
        for start in range(0, n_fit - b_train + 1, b_train):
            idx = order[start : start + b_train]
            xb = x_fit[idx]
            yb = y_fit[idx]

            h, mu, log_sigma, t_s = _forward(xb, params, dy)
            inv_var = np.exp(-2.0 * log_sigma)
            diff = mu - yb

            # Exact gradient of mean_i sum_k [log_sigma + 0.5 * (y - mu)^2 * exp(-2 log_sigma)]
            inv_b = np.float32(1.0 / b_train)
            g_mu = diff * inv_var * inv_b
            g_log_s = (1.0 - (diff * diff) * inv_var) * inv_b
            g_raw_s = g_log_s * (1.0 - t_s * t_s)
            g_out = np.concatenate((g_mu, g_raw_s), axis=1)

            g_w2 = h.T @ g_out
            g_b2 = g_out.sum(axis=0)
            g_wl = xb.T @ g_out
            g_h = (g_out @ params[2].T) * (1.0 - h * h)
            g_w1 = xb.T @ g_h
            g_b1 = g_h.sum(axis=0)

            grads = [g_w1, g_b1, g_w2, g_b2, g_wl]
            gnorm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads)))
            if gnorm > 5.0:
                clip = np.float32(5.0 / gnorm)
                grads = [g * clip for g in grads]

            step += 1
            b1_corr = np.float32(1.0 - 0.9**step)
            b2_corr = np.float32(1.0 - 0.999**step)
            lr_f = np.float32(cur_lr)
            for p, g, wd, first, second in zip(params, grads, wds, m1, m2):
                first *= 0.9
                first += 0.1 * g
                second *= 0.999
                second += 0.001 * (g * g)
                if wd > 0.0:
                    p *= np.float32(1.0 - cur_lr * wd)
                p -= lr_f * (first / b1_corr) / (np.sqrt(second / b2_corr) + np.float32(1e-8))

        val_gain = _eval_gain(x_val, y_val, params)
        if val_gain > best_val + 1e-4:
            best_val = val_gain
            best_params = [p.copy() for p in params]
            wait = 0
        elif epoch + 1 >= warmup_epochs:
            wait += 1
            if wait >= patience:
                break

    return best_params


def estimate_mi(x: np.ndarray, y: np.ndarray, *, seed: int = 0) -> float:
    """Estimate I(X; Y) in nats via cross-fitted Difference of Entropies (DoE)."""
    x = _as_2d_float(x, "X")
    y = _as_2d_float(y, "Y")
    if len(x) != len(y):
        raise ValueError(f"X and Y must have the same number of rows ({len(x)} vs {len(y)}).")
    n = len(x)
    if n < 64:
        return 0.0

    x_keep = x.max(axis=0) != x.min(axis=0)
    y_keep = y.max(axis=0) != y.min(axis=0)
    if not x_keep.any() or not y_keep.any():
        return 0.0
    x = x[:, x_keep]
    y = y[:, y_keep]

    zx_all = _column_normal_scores_f32(x)
    y_cont = _spread_ties_columns(y, np.random.default_rng([seed, 104729]))
    folds = 4
    part = np.random.default_rng(seed).permutation(n) % folds

    wd_x = 0.04 if x.shape[1] >= 128 else 0.01
    batch_size = min(256, max(32, n // 16))

    fold_estimates = []
    for f in range(folds):
        tr_idx = np.flatnonzero(part != f)
        te_idx = np.flatnonzero(part == f)
        zx_tr, zx_te = zx_all[tr_idx], zx_all[te_idx]
        zy_tr, zy_te = _fit_apply_rank_normal_f32(y_cont[tr_idx], y_cont[te_idx])
        wy_tr, wy_te = _whiten_y(zy_tr, zy_te)

        n_tr = len(tr_idx)
        inner_perm = np.random.default_rng([seed, f, 53]).permutation(n_tr)
        n_val = max(32, int(0.15 * n_tr))
        val_i, fit_i = inner_perm[:n_val], inner_perm[n_val:]

        best_params = _train_doe_fold(
            zx_tr[fit_i],
            wy_tr[fit_i],
            zx_tr[val_i],
            wy_tr[val_i],
            hidden=64,
            epochs=45,
            batch_size=batch_size,
            lr=3e-3,
            wd_x=wd_x,
            patience=8,
            rng=np.random.default_rng([seed, f, 89]),
        )
        fold_estimates.append(_eval_gain(zx_te, wy_te, best_params))

    return float(np.mean(fold_estimates))
