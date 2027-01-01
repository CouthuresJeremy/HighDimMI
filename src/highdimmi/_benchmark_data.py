"""Content fingerprints for the paired arrays used by benchmark estimators.

Each dataset has an exact SHA-256 digest and a numerical sketch. The digest changes
when a math library rounds one value differently, so it only matches on platforms
that reproduce the recorded environment bit for bit. The sketch holds the root mean
square and a few random signed sums of each array, which can be compared within a
tolerance on any platform.
"""

import hashlib
import json

import numpy as np


def _array_digest(values):
    rows = np.asarray(values)
    if rows.dtype.kind not in "biufSU":
        raise ValueError("Dataset fingerprints require numeric or string arrays.")
    rows = np.ascontiguousarray(rows, dtype=rows.dtype.newbyteorder("<"))
    header = json.dumps([rows.dtype.str, rows.shape], separators=(",", ":")).encode()
    digest = hashlib.sha256()
    digest.update(header + b"\0")
    digest.update(memoryview(rows.reshape(-1).view(np.uint8)))
    return digest.digest()


SKETCH_SIZE = 4


def _signs(axis, shape, length):
    # SHAKE bits keep the signs independent of the NumPy version and platform.
    seed = f"highdimmi-sketch-v1 {axis} {tuple(map(int, shape))}".encode()
    count = length * SKETCH_SIZE
    bits = np.frombuffer(hashlib.shake_256(seed).digest((count + 7) // 8), np.uint8)
    return 1.0 - 2.0 * np.unpackbits(bits, count=count).reshape(length, SKETCH_SIZE)


def _array_sketch(values):
    """Return the RMS and random signed sums, scaled so each is comparable to the RMS."""
    rows = np.asarray(values)
    if rows.dtype.kind not in "biuf":
        return None
    matrix = rows.reshape(len(rows), -1).astype(np.float64, copy=False)
    sums = matrix @ _signs("columns", rows.shape, matrix.shape[1])
    sums = (sums * _signs("rows", rows.shape, len(matrix))).sum(axis=0)
    rms = np.sqrt(np.mean(matrix**2))
    return np.array([rms, *(sums / np.sqrt(matrix.size))])


def _format_sketch(x_sketch, y_sketch):
    if x_sketch is None or y_sketch is None:
        return ""
    return " ".join(f"{value:.12g}" for value in (*x_sketch, *y_sketch))


def sketch_distance(first, second):
    """Return the largest sketch difference relative to each array's RMS."""
    pairs = [np.array(text.split(), dtype=float) for text in (first, second)]
    if any(values.shape != (2 * (SKETCH_SIZE + 1),) for values in pairs):
        return np.inf
    a, b = (values.reshape(2, -1) for values in pairs)
    scale = np.maximum(np.maximum(a[:, :1], b[:, :1]), np.finfo(float).tiny)
    return float(np.max(np.abs(a - b) / scale))


def _dataset_row(x, y, x_digest, x_sketch, *, case, replicate, seed, kind, informative):
    digest = hashlib.sha256(b"highdimmi-paired-v1\0" + x_digest + _array_digest(y))
    return {
        "kind": kind,
        "case": case,
        "replicate": replicate,
        "seed": seed,
        "n_samples": len(x),
        "x_features": x.shape[1] if x.ndim == 2 else 1,
        "y_features": y.shape[1] if y.ndim == 2 else 1,
        "informative_features": informative,
        "dataset_sha256": digest.hexdigest(),
        "dataset_sketch": _format_sketch(x_sketch, _array_sketch(y)),
    }


def dataset_rows(x, outcomes, *, replicate, seed, kind="continuous-ordinal"):
    """Fingerprint X once and each paired outcome in the same row order."""
    x_digest, x_sketch = _array_digest(x), _array_sketch(x)
    for label, (y, _) in outcomes.items():
        case, informative = label if isinstance(label, tuple) else (label, "")
        yield _dataset_row(
            x,
            y,
            x_digest,
            x_sketch,
            case=case,
            replicate=replicate,
            seed=seed,
            kind=kind,
            informative=informative,
        )
