"""
Plot classifier accuracy before and after LoRA fine-tuning for two SLMs.

Slope chart comparing off-the-shelf Experiment 1 accuracy against 1-epoch LoRA
fine-tuning, with horizontal reference lines for 5-class random chance (20%)
and Gemini 3.1 Flash Lite on the same prompt (81.0%).

Sources:
    - Before LoRA: `results/phase3/offline_eval/six_variant_report.md` (§2.1,
      Experiment 1 column for `llama3.2:3b`, `qwen3:8b`, and Gemini).
    - After LoRA: `results/phase3/lora/offline_eval/llama3_2_3b_exp1_rule_sft_1epoch.summary.md`
      and `qwen3_8b_exp1_rule_sft_1epoch.summary.md`.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import rcParams

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "results" / "phase3" / "lora" / "figures" / "lora_recovery.png"

DATA = {
    "llama3.2:3b": {"before": 0.302, "after": 0.984, "colour": "#c44e52"},
    "qwen3:8b":    {"before": 0.280, "after": 1.000, "colour": "#4c72b0"},
}
GEMINI_E1 = 0.810
RANDOM_BASELINE = 0.20


def main() -> None:
    rcParams["font.family"] = "sans-serif"
    rcParams["font.sans-serif"] = ["Liberation Sans", "Arial", "DejaVu Sans"]

    fig, ax = plt.subplots(figsize=(9, 4.1))

    x_before, x_after = 0.0, 1.0

    ax.axhline(GEMINI_E1, color="#555555", linestyle="--", linewidth=1.0, zorder=1)
    ax.text(1.32, GEMINI_E1, f"Gemini-3.1-flash-lite\n(same E1 prompt, {GEMINI_E1*100:.1f}%)",
            ha="left", va="center", fontsize=8.5, color="#333333")

    ax.axhline(RANDOM_BASELINE, color="#999999", linestyle=":", linewidth=1.0, zorder=1)
    ax.text(1.32, RANDOM_BASELINE, f"Random baseline\n(5-class, {RANDOM_BASELINE*100:.0f}%)",
            ha="left", va="center", fontsize=8.5, color="#666666")

    for model, d in DATA.items():
        ax.plot(
            [x_before, x_after], [d["before"], d["after"]],
            color=d["colour"], linewidth=2.2,
            marker="o", markersize=9, markeredgecolor="white", markeredgewidth=1.2,
            zorder=3, label=model,
        )

    # Stagger value labels at each end so the two models don't overlap.
    # Before: llama (30.2%) above its marker, qwen (28.0%) below.
    # After:  qwen (100.0%) above its marker, llama (98.4%) below.
    label_offsets = {
        "llama3.2:3b": {"before_dy": +0.032, "before_va": "bottom",
                        "after_dy":  -0.032, "after_va":  "top"},
        "qwen3:8b":    {"before_dy": -0.032, "before_va": "top",
                        "after_dy":  +0.032, "after_va":  "bottom"},
    }
    for model, d in DATA.items():
        off = label_offsets[model]
        ax.text(x_before - 0.04, d["before"] + off["before_dy"],
                f"{d['before']*100:.1f}%",
                ha="right", va=off["before_va"], fontsize=10,
                color=d["colour"], fontweight="bold")
        ax.text(x_after + 0.04, d["after"] + off["after_dy"],
                f"{d['after']*100:.1f}%",
                ha="left", va=off["after_va"], fontsize=10,
                color=d["colour"], fontweight="bold")

    ax.set_xticks([x_before, x_after])
    ax.set_xticklabels(["Before LoRA\n(E1 prompt, off-the-shelf)",
                        "After LoRA\n(1 epoch, 10k rule-labelled examples)"],
                       fontsize=10)
    ax.set_xlim(-0.35, 1.85)

    ax.set_ylim(0, 1.08)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_ylabel("Classifier accuracy on 500-state panel")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle=":", color="grey", alpha=0.4)
    ax.set_axisbelow(True)

    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.58), frameon=False, fontsize=10)

    ax.set_title("LoRA recovery: classifier accuracy before vs after fine-tuning",
                 fontsize=12, pad=12)

    fig.tight_layout()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=180, bbox_inches="tight")
    print(f"Saved {OUT_PATH.relative_to(REPO_ROOT)}")


def print_table() -> None:
    header = f"{'Model':<14} {'Before LoRA':>12} {'After LoRA':>12} {'Delta':>10}"
    print(header)
    print("-" * len(header))
    for model, d in DATA.items():
        b, a = d["before"] * 100, d["after"] * 100
        print(f"{model:<14} {b:>11.1f}% {a:>11.1f}% {a - b:>+9.1f}pp")
    print(f"\nReferences: Gemini-3.1-flash-lite on E1 = {GEMINI_E1*100:.1f}% | "
          f"Random (5-class) = {RANDOM_BASELINE*100:.0f}%")


if __name__ == "__main__":
    main()
    print()
    print_table()
