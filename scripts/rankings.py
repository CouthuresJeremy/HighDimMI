"""Selection and coverage rules shared by the submission and publication tools."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "highdimmi"))
from _low_dim_protocol import SUITES as LOW_DIM_SUITES  # noqa: E402

RANKED_SUITES = ("fitted-models", "multi-index", "additive-noise", "fixed-width")
RANKINGS = {
    "vector-scalar": RANKED_SUITES,
    "vector-vector": ("vector-vector",),
    "vector-low-dim": LOW_DIM_SUITES,
}
SUITE_ORDER = tuple(suite for suites in RANKINGS.values() for suite in suites)


def selected_rankings(meta):
    """Old submissions retain their original scalar and optional vector coverage."""
    selected = meta.get("rankings")
    if "rankings" not in meta:
        if "vector-vector" in meta["supported_shapes"].lower():
            return ["vector-scalar", "vector-vector"]
        return ["vector-scalar"]
    if (
        not isinstance(selected, list)
        or not selected
        or any(not isinstance(item, str) or item not in RANKINGS for item in selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError(
            f"rankings must be a nonempty list of distinct values from {list(RANKINGS)}"
        )
    return selected


def selected_suites(meta):
    return [suite for ranking in selected_rankings(meta) for suite in RANKINGS[ranking]]
