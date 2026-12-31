"""Derive benchmark summaries and published figures from replicate CSVs."""

import csv
import math
from pathlib import Path
from statistics import mean

from .model_benchmarks import MODEL_CASES
from .noise_benchmarks import ACTIVE_COUNTS, FIXED_WIDTH
from .scalar_benchmarks import METHODS, MODEL_METHODS

_METHOD_LABELS = dict(
    zip(
        MODEL_METHODS,
        (
            "Copula",
            "KSG",
            "Screened",
            "Ridge copula",
            "FlexCode",
            "Spline flow",
            "Gaussian",
            "Student-t",
            "Separate Gaussian flow",
            "Histogram",
            "Product partition",
            "Partitioned copula",
            "Partitioned flow",
            "Gaussian mixture",
            "Joint flow",
            "MINE",
        ),
    )
)
_CONDITION_FIELDS = (
    "kind",
    "case",
    "seed",
    "n_samples",
    "x_features",
    "y_features",
    "informative_features",
    "noise_features",
    "noise_fraction",
    "method",
)


def summarize_replicates(path, *, relative_error=False):
    """Return one mean, signed bias, and RMSE per dataset condition and method."""
    groups = {}
    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {
            "case",
            "replicate",
            "seed",
            "n_samples",
            "x_features",
            "y_features",
            "method",
            "true_mi_nats",
            "mi_nats",
        }
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} needs one raw estimate per replicate and method.")
        fields = tuple(
            field for field in _CONDITION_FIELDS if field in reader.fieldnames
        )
        for row in reader:
            condition = tuple(row[field] for field in fields)
            replicate = int(row["replicate"])
            truth, estimate = float(row["true_mi_nats"]), float(row["mi_nats"])
            error = estimate - truth
            if not all(map(math.isfinite, (truth, estimate, error))):
                raise ValueError(
                    f"Nonfinite benchmark result on line {reader.line_num}."
                )
            if row.get("error_nats") and not math.isclose(
                float(row["error_nats"]), error, rel_tol=1e-12, abs_tol=1e-14
            ):
                raise ValueError(
                    f"Signed error disagrees with estimate minus truth on line {reader.line_num}."
                )
            estimates = groups.setdefault(condition, {})
            if replicate in estimates:
                raise ValueError(
                    f"Duplicate benchmark replicate on line {reader.line_num}."
                )
            estimates[replicate] = (truth, estimate)
    if not groups:
        raise ValueError(f"No benchmark estimates in {path}.")

    references = {}
    for condition, estimates in groups.items():
        truth = next(iter(estimates.values()))[0]
        reference = references.setdefault(condition[:-1], (truth, set(estimates)))
        if reference != (truth, set(estimates)) or any(
            value != truth for value, _ in estimates.values()
        ):
            raise ValueError(
                f"Reference MI or replicate coverage differs for {condition}."
            )
        values = [estimate for _, estimate in estimates.values()]
        errors = [estimate - truth for estimate in values]
        summary = {
            **dict(zip(fields, condition)),
            "repeats": len(values),
            "true_mi_nats": truth,
            "mean_mi_nats": mean(values),
            "bias_nats": mean(errors),
            "rmse_nats": math.sqrt(mean(error**2 for error in errors)),
        }
        if relative_error:
            summary["signed_relative_error_pct"] = _signed_relative_error_pct(summary)
        yield summary


def _figure_index(rows, fields):
    indexed = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in indexed:
            raise ValueError(
                f"Figure input contains multiple configurations for {key}."
            )
        indexed[key] = row
    return indexed


def _signed_relative_error_pct(row):
    truth = row["true_mi_nats"]
    return 100 * row["bias_nats"] / truth if truth > 0 else None


def _plot_fitted_models(plt, rows, path):
    from itertools import product

    import numpy as np
    from matplotlib.colors import SymLogNorm
    from matplotlib.ticker import FuncFormatter

    labels = (
        "Independent",
        "Dense\nGaussian",
        "Sparse\nnonlinear",
        "Scale\nonly",
        "Separate\nshear",
        "Student-t\nmodel",
        "Label\nmixture",
        "Local\ncopulas",
        "Rare\nlabels",
    )
    index = _figure_index(rows, ("case", "method"))
    errors = np.array(
        [
            [_signed_relative_error_pct(index[case, method]) for case in MODEL_CASES]
            for method in MODEL_METHODS
        ],
        dtype=float,
    )
    limit = max(100.0, math.ceil(np.nanmax(np.abs(errors)) / 100) * 100)
    colors = plt.get_cmap("RdBu_r").with_extremes(bad="#eef1f4")
    norm = SymLogNorm(linthresh=100, vmin=-limit, vmax=limit)
    fig, axis = plt.subplots(figsize=(11.8, 7.7), layout="constrained")
    heat = axis.imshow(
        np.ma.masked_invalid(errors), cmap=colors, norm=norm, aspect="auto"
    )
    headings = []
    for case, label in zip(MODEL_CASES, labels):
        truth = index[case, MODEL_METHODS[0]]["true_mi_nats"]
        headings.append(
            f"{label}\n{truth:.3f} nats"
            if truth > 0
            else f"{label}\nBias (nats)\nTrue MI = 0"
        )
    axis.set_xticks(range(len(labels)), headings, fontsize=9)
    axis.set_yticks(
        range(len(MODEL_METHODS)),
        [_METHOD_LABELS[method] for method in MODEL_METHODS],
        fontsize=9,
    )
    axis.axhline(len(METHODS) - 0.5, color="#526073", linewidth=1.6)
    axis.axvline(0.5, color="#526073", linewidth=1.6)
    axis.set_title(
        "Signed relative mutual information error",
        loc="left",
        fontsize=15,
        fontweight="semibold",
        pad=15,
    )
    axis.set_xlabel("Benchmark channel and true mutual information")
    for row, column in product(range(len(MODEL_METHODS)), range(len(labels))):
        error = errors[row, column]
        if np.isnan(error):
            bias = index[MODEL_CASES[column], MODEL_METHODS[row]]["bias_nats"]
            annotation = f"{bias:+.4f}" if round(bias, 4) else "0.0000"
            color = "#1a1822"
        else:
            red, green, blue, _ = colors(norm(error))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            color = "white" if luminance < 0.53 else "#1a1822"
            annotation = f"{error:+.1f}%" if round(error, 1) else "0.0%"
        axis.text(
            column,
            row,
            annotation,
            color=color,
            ha="center",
            va="center",
            fontsize=8,
        )
    for spine in axis.spines.values():
        spine.set_visible(False)
    ticks = [
        tick for tick in (-1000, -100, -50, 0, 50, 100, 1000) if abs(tick) <= limit
    ]
    fig.colorbar(
        heat,
        ax=axis,
        label="Signed relative error",
        ticks=ticks,
        format=FuncFormatter(lambda value, _: f"{value:+g}%" if value else "0%"),
        shrink=0.83,
        pad=0.02,
    )
    fig.savefig(
        path,
        dpi=180,
        facecolor="white",
        metadata={
            "Title": "Signed relative mutual information error across nine fitted-model benchmarks"
        },
    )
    plt.close(fig)


def _plot_fixed_noise(plt, rows, path):
    cases = ("student-t", "clayton", "wrapped-von-mises")
    case_labels = ("Student‑t", "Clayton", "Wrapped von Mises")
    fractions = ["0%", "50%", "75%", "93.75%", "98.44%", "99.90%"]
    styles = (
        ("#687887", "o", "--"),
        ("#815bad", "x", ":"),
        ("#b4561c", "^", "-."),
        ("#17659b", "s", "-"),
        ("#06826d", "D", "-"),
        ("#b72669", "P", "-"),
    )
    if {int(row["x_features"]) for row in rows} != {FIXED_WIDTH}:
        raise ValueError(
            f"The published fixed-noise figure expects {FIXED_WIDTH} predictors."
        )
    index = _figure_index(rows, ("case", "informative_features", "method"))
    fig, panels = plt.subplots(1, 3, sharey=True, figsize=(12.8, 4.65))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.87, bottom=0.29, wspace=0.11)
    for axis, case, label in zip(panels, cases, case_labels):
        truth = index[case, str(ACTIVE_COUNTS[0]), METHODS[0]]["true_mi_nats"]
        axis.axhline(
            truth,
            color="#212932",
            linestyle=(0, (5, 3)),
            linewidth=1.5,
            label="Exact MI",
            zorder=2,
        )
        for method, (color, marker, linestyle) in zip(METHODS, styles):
            estimates = [
                index[case, str(count), method]["mean_mi_nats"]
                for count in ACTIVE_COUNTS
            ]
            axis.plot(
                range(len(ACTIVE_COUNTS)),
                estimates,
                color=color,
                marker=marker,
                linestyle=linestyle,
                markersize=4.5,
                linewidth=1.5,
                label=_METHOD_LABELS[method],
            )
        axis.set_title(label, fontweight="semibold", loc="left", pad=10)
        axis.set_xticks(range(len(ACTIVE_COUNTS)), labels=fractions, fontsize=9)
        axis.set_ylim(-0.02, 0.62)
        axis.grid(axis="y", color="#e3e7ea")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#949da5")
    panels[0].set_ylabel("Mean estimated MI (nats)")
    fig.supxlabel("Uninformative predictors (% of 1,024)", y=0.19)
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=7,
        frameon=False,
        bbox_to_anchor=(0.5, 0.045),
        fontsize=10,
    )
    fig.savefig(
        path,
        dpi=180,
        facecolor="white",
        metadata={"Title": "Mutual information estimates at fixed predictor width"},
    )
    plt.close(fig)


def _plot_noise_comparison(plt, input_dir, path):
    import numpy as np
    from matplotlib.colors import SymLogNorm
    from matplotlib.ticker import FuncFormatter

    scenarios = ("student-t", "clayton", "wrapped-von-mises")
    labels = ("Student‑t", "Clayton", "Wrapped von Mises")
    protocols = (
        ("Additive noise", "non-gaussian-noise-all-methods.csv"),
        ("Fixed width", "non-gaussian-noise-fixed-all-methods.csv"),
    )
    panels = []
    for label, filename in protocols:
        rows = [
            row
            for row in summarize_replicates(input_dir / filename)
            if row["true_mi_nats"] > 0
        ]
        index = _figure_index(rows, ("case", "noise_fraction", "method"))
        fractions = sorted({row["noise_fraction"] for row in rows}, key=float)
        matrices = [
            np.asarray(
                [
                    [
                        _signed_relative_error_pct(index[case, fraction, method])
                        for fraction in fractions
                    ]
                    for method in MODEL_METHODS
                ]
            )
            for case in scenarios
        ]
        truths = [
            index[case, fractions[0], MODEL_METHODS[0]]["true_mi_nats"]
            for case in scenarios
        ]
        panels.append((label, fractions, matrices, truths))

    limit = max(
        100.0,
        math.ceil(
            max(
                np.max(np.abs(matrix))
                for _, _, matrices, _ in panels
                for matrix in matrices
            )
            / 100
        )
        * 100,
    )
    colors = plt.get_cmap("RdBu_r")
    norm = SymLogNorm(linthresh=100, vmin=-limit, vmax=limit)
    fig, axes = plt.subplots(2, 3, sharey=True, figsize=(18, 12), layout="constrained")
    for (protocol, fractions, matrices, truths), axes_row in zip(panels, axes):
        axes_row[0].set_ylabel(protocol, fontweight="semibold")
        for axis, matrix, label, truth in zip(axes_row, matrices, labels, truths):
            heat = axis.imshow(matrix, cmap=colors, norm=norm, aspect="auto")
            axis.set_title(f"{label} · true MI {truth:.3f} nats", fontsize=12)
            axis.set_xticks(
                range(len(fractions)),
                [
                    f"{float(value) * 100:.2f}".rstrip("0").rstrip(".") + "%"
                    for value in fractions
                ],
            )
            axis.set_yticks(
                range(len(MODEL_METHODS)),
                [_METHOD_LABELS[method] for method in MODEL_METHODS],
            )
            axis.axhline(len(METHODS) - 0.5, color="#526073", linewidth=1.3)
            for (row, column), value in np.ndenumerate(matrix):
                red, green, blue, _ = colors(norm(value))
                luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                annotation = f"{value:+.1f}" if round(value, 1) else "0.0"
                axis.text(
                    column,
                    row,
                    annotation,
                    color="white" if luminance < 0.53 else "#1a1822",
                    ha="center",
                    va="center",
                    fontsize=8,
                )
            for spine in axis.spines.values():
                spine.set_visible(False)
    fig.supxlabel("Uninformative predictors (% of total)")
    fig.suptitle(
        "Signed relative MI error across the two noise sweeps",
        fontweight="semibold",
        fontsize=16,
    )
    ticks = [
        tick
        for tick in (-500, -200, -100, -50, 0, 50, 100, 200, 500)
        if abs(tick) <= limit
    ]
    fig.colorbar(
        heat,
        ax=axes,
        label="Signed relative error (%)",
        ticks=ticks,
        format=FuncFormatter(lambda value, _: f"{value:+g}%" if value else "0%"),
        shrink=0.8,
        pad=0.02,
    )
    fig.savefig(
        path,
        dpi=180,
        facecolor="white",
        metadata={
            "Title": "Signed relative mutual information error across both noise sweeps"
        },
    )
    plt.close(fig)


def reproduce_figures(input_dir, output_dir, *, noise_comparison=False):
    """Render the published benchmark PNGs independently of estimator fitting."""
    try:
        import matplotlib
    except ImportError as error:
        raise ValueError('Install the "figures" extra to render plots.') from error
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    configurations = {
        "fitted-models": _plot_fitted_models,
        "non-gaussian-noise-fixed": _plot_fixed_noise,
    }
    for stem, render in configurations.items():
        rows = list(summarize_replicates(input_dir / f"{stem}.csv"))
        path = output_dir / f"{stem}.png"
        render(plt, rows, path)
        yield path
    if noise_comparison:
        path = output_dir / "noise-sweeps-relative-error.png"
        _plot_noise_comparison(plt, input_dir, path)
        yield path
