"""Figure of this folder: break-even budget of B and the embedding warm-up.

    python results/code_djam_breakeven_warmup_dropout01/plot_breakeven.py

Left: final test bpb against the token budget (5M, 10M, 50M). The 50M A and B runs are
read from ../code50_djam_corrected_dropout01. Right: validation bpb during the 5M runs.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "code50_djam_corrected_dropout01"
TOK = 65536 / 1e6
SERIES = [  # label, colour, line style, {budget: run folder}, key in final_eval
    ("A keep GPT-2", "#52514e", "--", {5: HERE / "breakeven/A_5M", 10: HERE / "breakeven/A_10M", 50: REF / "A"}, "old"),
    ("B FVT swap", "#2a78d6", "-", {5: HERE / "breakeven/B_5M", 10: HERE / "breakeven/B_10M", 50: REF / "B"}, "new"),
    ("B + 1M-token embedding warm-up", "#eb6834", "-",
     {b: HERE / f"warmup/B_warmup1M_{b}M" for b in (5, 10, 50)}, "new"),
]


def rows(run):
    return [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]


def main():
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for label, colour, ls, runs, key in SERIES:
        xs = sorted(runs)
        ys = [next(r["final_eval"][key] for r in rows(runs[b]) if "final_eval" in r) for b in xs]
        left.plot(xs, ys, ls, color=colour, lw=2, marker="o", ms=5, label=label)
        evals = [r for r in rows(runs[5]) if "eval" in r]
        right.plot([r["step"] * TOK for r in evals], [r["eval"][key] for r in evals], ls,
                   color=colour, lw=2, marker="o", ms=4, label=label)
    left.set_xscale("log"); left.minorticks_off(); left.set_xticks([5, 10, 50], ["5M", "10M", "50M"])
    left.set_xlabel("Token budget (log scale)"); left.set_ylabel("Test bpb (lower is better)")
    left.set_title("Final score per budget", fontsize=10)
    right.axvline(1.0, color="#b0afaa", lw=1, ls=":")
    right.text(1.05, right.get_ylim()[1], " warm-up ends", va="top", fontsize=8, color="#52514e")
    right.set_xlabel("Training tokens (M), 5M runs"); right.set_ylabel("Validation bpb (200 docs)")
    right.set_title("Start of training", fontsize=10)
    for ax in (left, right):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
    left.legend(frameon=False, fontsize=8)
    fig.suptitle("Code: the FVT swap pays off between 10M and 50M tokens; the warm-up does not help",
                 fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"breakeven_warmup.{ext}")


if __name__ == "__main__":
    main()
