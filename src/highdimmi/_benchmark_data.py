"""Content fingerprints for the paired arrays used by benchmark estimators."""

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


def _dataset_row(x, y, x_digest, *, case, replicate, seed, kind, informative):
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
    }


def dataset_rows(x, outcomes, *, replicate, seed, kind="continuous-ordinal"):
    """Fingerprint X once and each paired outcome in the same row order."""
    x_digest = _array_digest(x)
    for label, (y, _) in outcomes.items():
        case, informative = label if isinstance(label, tuple) else (label, "")
        yield _dataset_row(
            x,
            y,
            x_digest,
            case=case,
            replicate=replicate,
            seed=seed,
            kind=kind,
            informative=informative,
        )
