"""Dataset identities shared by the generator and the dependency-free site build."""

from itertools import product

WIDTHS = (2, 4, 8)
LEVELS = (0.05, 0.5, 1.5)
PATTERNS = ("independent", "single", "distributed", "redundant")
SUITES = tuple(f"vector-{pattern}" for pattern in PATTERNS)
SEED = 89
SAMPLES = 20_000
PREDICTORS = 1024
REPEATS = 2


def conditions(pattern):
    """Yield stable case IDs and their population references."""
    if pattern not in PATTERNS:
        raise ValueError(f"Unknown dependence pattern: {pattern}")
    levels = (0.0,) if pattern == "independent" else LEVELS
    for width, truth in product(WIDTHS, levels):
        for family in ("gaussian", "shear"):
            yield f"{family}-y{width}-mi{truth:g}", width, truth
