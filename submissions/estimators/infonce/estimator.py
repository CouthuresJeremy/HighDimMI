"""Cross-fitted, regularized InfoNCE / CPC neural mutual information estimator.

Implements the multi-sample contrastive lower bound of van den Oord et al. (2018)
and Poole et al. (ICML 2019) using a separable residual MLP critic

    f(x, y) = u_theta(x)^T v_phi(y) / sqrt(m)

trained with AdamW, L2 weight decay, and inner-validation early stopping in pure
NumPy (float32). Evaluating all B x B pairs in a minibatch requires a single
(B, m) @ (m, B) matrix product, keeping CPU runtime to a few seconds per dataset
while supporting both Vector-Scalar and Vector-Vector inputs.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, ndtri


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


def _encode(
    x: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, wl: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    h = np.tanh(x @ w1 + b1)
    u = h @ w2 + x @ wl + b2
    return h, u


def _eval_infonce(
    x: np.ndarray,
    y: np.ndarray,
    params: list[np.ndarray],
    *,
    batch_size: int,
    repeats: int,
    rng: np.random.Generator,
) -> float:
    """Exact held-out InfoNCE lower bound averaged over random minibatches."""
    wx1, bx1, wx2, bx2, wxl, wy1, by1, wy2, by2, wyl = params
    _, u_all = _encode(x, wx1, bx1, wx2, bx2, wxl)
    _, v_all = _encode(y, wy1, by1, wy2, by2, wyl)
    scale = np.float32(1.0 / np.sqrt(u_all.shape[1]))
    n = len(x)
    b = min(batch_size, n)
    if b < 2:
        return 0.0
    total = 0.0
    count = 0
    for _ in range(repeats):
        perm = rng.permutation(n)
        for start in range(0, n - b + 1, b):
            idx = perm[start : start + b]
            scores = (u_all[idx] @ v_all[idx].T) * scale
            scores = np.clip(scores, -30.0, 30.0).astype(np.float64)
            diag = np.diag(scores)
            lse_row = logsumexp(scores, axis=1)
            lse_col = logsumexp(scores, axis=0)
            mi_batch = np.log(b) - 0.5 * (np.mean(lse_row - diag) + np.mean(lse_col - diag))
            total += float(mi_batch)
            count += 1
    return total / max(count, 1)


def _train_infonce_fold(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden: int,
    emb: int,
    epochs: int,
    batch_size: int,
    lr: float,
    wd_x: float,
    wd_y: float,
    patience: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    dx, dy = x_fit.shape[1], y_fit.shape[1]
    scale_x = np.float32(1.0 / np.sqrt(dx))
    scale_y = np.float32(1.0 / np.sqrt(dy))
    scale_h = np.float32(0.05 / np.sqrt(hidden))

    wx1 = (rng.standard_normal((dx, hidden)) * scale_x).astype(np.float32)
    bx1 = np.zeros(hidden, dtype=np.float32)
    wx2 = (rng.standard_normal((hidden, emb)) * scale_h).astype(np.float32)
    bx2 = np.zeros(emb, dtype=np.float32)
    wxl = np.zeros((dx, emb), dtype=np.float32)

    wy1 = (rng.standard_normal((dy, hidden)) * scale_y).astype(np.float32)
    by1 = np.zeros(hidden, dtype=np.float32)
    wy2 = (rng.standard_normal((hidden, emb)) * scale_h).astype(np.float32)
    by2 = np.zeros(emb, dtype=np.float32)
    wyl = (rng.standard_normal((dy, emb)) * (0.2 * scale_y)).astype(np.float32)

    params = [wx1, bx1, wx2, bx2, wxl, wy1, by1, wy2, by2, wyl]
    wds = [wd_x, 0.0, wd_y, 0.0, wd_x, wd_y, 0.0, wd_y, 0.0, wd_y]
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]

    # Epoch-0 zero-output baseline guarantees clean calibration under independence
    zero_params = [p.copy() for p in params]
    zero_params[2].fill(0.0)
    zero_params[4].fill(0.0)
    best_params = zero_params
    best_val = 0.0
    wait = 0

    val_rng_seed = int(rng.integers(0, 2**31 - 1))
    n_fit = len(x_fit)
    b_train = min(batch_size, n_fit)
    inv_sqrt_m = np.float32(1.0 / np.sqrt(emb))
    step = 0

    for epoch in range(epochs):
        cur_lr = lr * 0.5 * (1.0 + np.cos(np.pi * epoch / max(epochs, 1)))
        order = rng.permutation(n_fit)
        for start in range(0, n_fit - b_train + 1, b_train):
            idx = order[start : start + b_train]
            xb = x_fit[idx]
            yb = y_fit[idx]
            hx, u = _encode(xb, params[0], params[1], params[2], params[3], params[4])
            hy, v = _encode(yb, params[5], params[6], params[7], params[8], params[9])

            scores = (u @ v.T) * inv_sqrt_m
            # Numerically stable row and column softmax
            s_row = scores - scores.max(axis=1, keepdims=True)
            e_row = np.exp(np.clip(s_row, -30.0, 0.0))
            p_row = e_row / e_row.sum(axis=1, keepdims=True)

            s_col = scores - scores.max(axis=0, keepdims=True)
            e_col = np.exp(np.clip(s_col, -30.0, 0.0))
            p_col = e_col / e_col.sum(axis=0, keepdims=True)

            # dL/dS = 0.5 / B * ((p_row - I) + (p_col - I))
            gs = 0.5 * (p_row + p_col)
            gs[np.arange(b_train), np.arange(b_train)] -= 1.0
            gs *= np.float32(inv_sqrt_m / b_train)

            gu = gs @ v
            gv = gs.T @ u

            g_wx2 = hx.T @ gu
            g_bx2 = gu.sum(axis=0)
            g_wxl = xb.T @ gu
            g_hx = (gu @ params[2].T) * (1.0 - hx * hx)
            g_wx1 = xb.T @ g_hx
            g_bx1 = g_hx.sum(axis=0)

            g_wy2 = hy.T @ gv
            g_by2 = gv.sum(axis=0)
            g_wyl = yb.T @ gv
            g_hy = (gv @ params[7].T) * (1.0 - hy * hy)
            g_wy1 = yb.T @ g_hy
            g_by1 = g_hy.sum(axis=0)

            grads = [g_wx1, g_bx1, g_wx2, g_bx2, g_wxl, g_wy1, g_by1, g_wy2, g_by2, g_wyl]

            # Global gradient norm clip for numerical stability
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

        val_mi = _eval_infonce(
            x_val,
            y_val,
            params,
            batch_size=min(256, len(x_val)),
            repeats=2,
            rng=np.random.default_rng(val_rng_seed),
        )
        if val_mi > best_val + 1e-4:
            best_val = val_mi
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    return best_params


def estimate_mi(x: np.ndarray, y: np.ndarray, *, seed: int = 0) -> float:
    """Estimate I(X; Y) in nats via cross-fitted regularized InfoNCE."""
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

    # Scale L2 regularization slightly with ambient width to prevent high-d memorization
    wd_x = 0.08 if x.shape[1] >= 128 else 0.02
    wd_y = 0.02
    batch_size = min(256, max(32, n // 16))
    eval_batch = min(512, max(32, n // folds))

    fold_estimates = []
    for f in range(folds):
        tr_idx = np.flatnonzero(part != f)
        te_idx = np.flatnonzero(part == f)
        zx_tr, zx_te = zx_all[tr_idx], zx_all[te_idx]
        zy_tr, zy_te = _fit_apply_rank_normal_f32(y_cont[tr_idx], y_cont[te_idx])

        n_tr = len(tr_idx)
        inner_rng = np.random.default_rng([seed, f, 41])
        inner_perm = inner_rng.permutation(n_tr)
        n_val = max(32, int(0.15 * n_tr))
        val_i, fit_i = inner_perm[:n_val], inner_perm[n_val:]

        best_params = _train_infonce_fold(
            zx_tr[fit_i],
            zy_tr[fit_i],
            zx_tr[val_i],
            zy_tr[val_i],
            hidden=64,
            emb=32,
            epochs=35,
            batch_size=batch_size,
            lr=3e-3,
            wd_x=wd_x,
            wd_y=wd_y,
            patience=6,
            rng=np.random.default_rng([seed, f, 73]),
        )
        est = _eval_infonce(
            zx_te,
            zy_te,
            best_params,
            batch_size=eval_batch,
            repeats=4,
            rng=np.random.default_rng([seed, f, 131]),
        )
        fold_estimates.append(est)

    return float(np.mean(fold_estimates))
