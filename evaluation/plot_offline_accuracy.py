"""Headline figure: per-model accuracy across offline prompt variants.

Reads the offline classifier response CSVs and writes
figures/offline_classifier_line_chart.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "Phase 3" / "Offline Classifier Evaluation"
OUT_PNG = ROOT / "figures" / "offline_classifier_line_chart.png"

GEMINI = "gemini-3.1-flash-lite-preview"

# (key, folder, display label). FN and AF are offline controls, not live
# experiments; together they complete the context x label factorial panel.
PROMPT_VARIANTS = [
    ("E1", "Experiment 1", "E1\nformula"),
    ("E2", "Experiment 2", "E2\nthresholds"),
    ("E3", "Experiment 3", "E3\nfew-shot"),
    ("FN", "Financial Context Neutral Labels", "FN\nfin.+neutral"),
    ("AF", "Abstract Context Financial Labels", "AF\nabstract+fin."),
    ("E4", "Experiment 4", "E4\nabstract"),
]

# (display_name, csv_name, family, colour) — colour families: Qwen=blues, Gemma=greens,
# Llama=oranges, Phi=purple. Gemini handled separately as the control.
FAMILY_MARKERS = {"Gemma": "^", "Llama": "D", "Phi": "X", "Qwen": "o"}

SLM_STYLES = [
    ("gemma4:e2b", "gemma4:e2b", "Gemma", "#a1d99b"),
    ("gemma4:e4b", "gemma4:e4b", "Gemma", "#238b45"),
    ("llama3.2:3b", "llama3.2:3b", "Llama", "#fdae6b"),
    ("llama3.1:8b", "llama3.1:8b", "Llama", "#d94801"),
    ("phi4-mini", "phi4-mini", "Phi", "#807dba"),
    ("qwen3.5:4b", "qwen3.5:4b", "Qwen", "#9ecae1"),
    ("qwen2.5:7b", "qwen2.5:7b", "Qwen", "#4292c6"),
    ("qwen3:8b", "qwen3:8b", "Qwen", "#2171b5"),
    ("qwen3.5:9b", "qwen3.5:9b", "Qwen", "#08306b"),
]


def bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().eq("true")


def build_accuracy_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for index, (variant_key, folder, _) in enumerate(PROMPT_VARIANTS):
        variant_dir = RESULTS_DIR / folder
        if not variant_dir.exists():
            continue

        for path in sorted(variant_dir.glob("*.csv")):
            df = pd.read_csv(path)
            if df.empty or "model" not in df or "is_correct" not in df:
                continue

            rows.append(
                {
                    "variant_index": index,
                    "variant_key": variant_key,
                    "model": df["model"].iloc[0],
                    "accuracy": bool_series(df["is_correct"]).mean(),
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    df = build_accuracy_frame()
    pivot = (
        df.pivot(index="variant_index", columns="model", values="accuracy")
        .reindex(range(len(PROMPT_VARIANTS)))
    )
    x_positions = list(pivot.index)
    x_labels = [label for _, _, label in PROMPT_VARIANTS]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    # Chance line (5 balanced classes -> 0.20). Label sits just outside the
    # plotting area on the right, level with the line.
    ax.axhline(0.20, color="grey", linestyle=":", linewidth=1, zorder=1)
    ax.annotate(
        "random guessing (1/5 classes)",
        xy=(1.0, 0.20), xycoords=ax.get_yaxis_transform(),
        xytext=(5, 0), textcoords="offset points",
        va="center", ha="left", fontsize=8, color="grey",
    )

    # SLM lines, grouped by family colour and marker shape.
    for display_name, csv_name, family, colour in SLM_STYLES:
        if csv_name not in pivot.columns:
            continue
        ax.plot(
            x_positions, pivot[csv_name].values,
            marker=FAMILY_MARKERS[family], markersize=4, linewidth=1.2,
            color=colour, label=display_name, zorder=2,
        )

    # Gemini control: thicker, dashed, distinct dark colour. Sits in the legend
    # alongside the SLMs but its style makes it visually separable.
    if GEMINI in pivot.columns:
        gemini_vals = pivot[GEMINI].values
        ax.plot(
            x_positions, gemini_vals,
            marker="s", markersize=5.5, linewidth=2.2,
            color="#000000", linestyle="--",
            label="gemini-3.1-flash-lite-preview", zorder=3,
        )

    ax.set_title(
        "Per-model offline classifier accuracy by prompt variant",
        fontsize=11, fontweight="semibold", pad=10,
    )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Prompt variant")
    ax.set_ylabel("Accuracy (proportion correctly classified)")
    ax.set_ylim(-0.05, 1.10)
    ax.set_xlim(min(x_positions) - 0.25, max(x_positions) + 0.25)
    ax.grid(axis="y", linestyle="-", linewidth=0.4, alpha=0.4)
    ax.set_axisbelow(True)

    # Build the legend grouped by family with a blank spacer between each block.
    # Gemini (control) sits at the top, then Gemma / Llama / Phi / Qwen in the
    # order their entries were defined.
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))

    family_blocks = [
        [GEMINI],
        [n for n, _, fam, _ in SLM_STYLES if fam == "Gemma"],
        [n for n, _, fam, _ in SLM_STYLES if fam == "Llama"],
        [n for n, _, fam, _ in SLM_STYLES if fam == "Phi"],
        [n for n, _, fam, _ in SLM_STYLES if fam == "Qwen"],
    ]

    spacer = Line2D([0], [0], color="none", label="")
    ordered_handles: list = []
    ordered_labels: list = []
    for block_idx, block in enumerate(family_blocks):
        if block_idx > 0:
            ordered_handles.append(spacer)
            ordered_labels.append(" ")
        for name in block:
            if name not in by_label:
                continue
            ordered_handles.append(by_label[name])
            ordered_labels.append(name)

    legend = ax.legend(
        ordered_handles, ordered_labels,
        loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
        fontsize=8.5, title="Model (by family)", title_fontsize=9,
        labelspacing=0.2,
    )
    legend.get_title().set_fontweight("bold")
    # Shrink the spacer rows so the inter-family gap is smaller than the
    # within-family row gap.
    for text in legend.get_texts():
        if text.get_text().strip() == "":
            text.set_fontsize(1)

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight")
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
