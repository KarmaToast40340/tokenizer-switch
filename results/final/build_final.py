"""Final table and figures, built from the run logs already in results/.

    python results/final/build_final.py

Nothing is copied: every number is read from the `log.jsonl` of the folder listed in RUNS.
To add a run, add its row to RUNS and rerun; a row whose folder does not exist yet is
written as `pending`.

Outputs, next to this file: final_runs.csv, final_tables.md, final_50m_bpb.{png,pdf},
ramp_cost_50m.{png,pdf}, budget_scaling.{png,pdf}.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
CODE, ZH = "code50_djam_corrected_dropout01", "chinese766353_corrected_dropout01"
RHO, BW = "code50_djam_rho_ablation_dropout01", "code_djam_breakeven_warmup_dropout01"
M200 = "code_zh200_mathieu_dropout01"
T1060 = "GTX 1060"

# domain, budget (M tokens), run label, family, folder under results/, GPU
RUNS = [
    ("code", 50, "A keep GPT-2", "keep", f"{CODE}/A", "RTX 5050"),
    ("code", 50, "B FVT swap", "swap_fvt", f"{CODE}/B", "RTX 5050"),
    ("code", 50, "C random-init swap", "swap_random", f"{CODE}/C", "RTX 5050"),
    ("code", 50, "E rho 0", "progressive", f"{RHO}/rho0", "RTX 5050"),
    ("code", 50, "E rho 0.25", "progressive", f"{RHO}/rho025", "RTX 5050"),
    ("code", 50, "E rho 0.5", "progressive", f"{CODE}/E", "RTX 5050"),
    ("code", 50, "E rho 0.75", "progressive", f"{RHO}/rho075", "RTX 5050"),
    ("code", 50, "B + embedding warm-up", "warmup", f"{BW}/warmup/B_warmup1M_50M", "RTX 5050"),
    ("chinese", 50, "A keep GPT-2", "keep", f"{ZH}/A", T1060),
    ("chinese", 50, "B FVT swap", "swap_fvt", f"{ZH}/B", T1060),
    ("chinese", 50, "E rho 0.1 (E-fast)", "progressive", "chinese_efast_rho01_v1/E-fast", "not recorded"),
    ("chinese", 50, "E rho 0.5", "progressive", f"{ZH}/E", T1060),
    ("chinese", 50, "E teacher-adaptive", "progressive", "chinese_teacher_adaptive_50m", T1060),
    # Smaller budgets (code only).
    ("code", 5, "A keep GPT-2", "keep", f"{BW}/breakeven/A_5M", "RTX 5050"),
    ("code", 5, "B FVT swap", "swap_fvt", f"{BW}/breakeven/B_5M", "RTX 5050"),
    ("code", 5, "B + embedding warm-up", "warmup", f"{BW}/warmup/B_warmup1M_5M", "RTX 5050"),
    ("code", 10, "A keep GPT-2", "keep", f"{BW}/breakeven/A_10M", "RTX 5050"),
    ("code", 10, "B FVT swap", "swap_fvt", f"{BW}/breakeven/B_10M", "RTX 5050"),
    ("code", 10, "B + embedding warm-up", "warmup", f"{BW}/warmup/B_warmup1M_10M", "RTX 5050"),
    # 200M (Mathieu's account). Code has no E at this budget.
    ("code", 200, "A keep GPT-2", "keep", f"{M200}/A_code", "RTX 5050"),
    ("code", 200, "B FVT swap", "swap_fvt", f"{M200}/B_code", "RTX 5050"),
    ("chinese", 200, "A keep GPT-2", "keep", f"{M200}/A_zh", "RTX 5050"),
    ("chinese", 200, "B FVT swap", "swap_fvt", f"{M200}/B_zh", "RTX 5050"),
    ("chinese", 200, "E rho 0.5", "progressive", f"{M200}/E_zh", "RTX 5050"),
]
SCALING = ("A keep GPT-2", "B FVT swap", "E rho 0.5")  # runs drawn against the budget
FAMILY = {  # label, colour (fixed order of the palette; A is the neutral reference)
    "keep": ("A: keep GPT-2", "#52514e"),
    "swap_fvt": ("B: FVT swap", "#2a78d6"),
    "progressive": ("E: progressive, union vocabulary", "#eb6834"),
    "swap_random": ("C: random-init swap", "#1baf7a"),
    "warmup": ("B + embedding warm-up", "#eda100"),
}
DOMAIN = {"code": ("Code (codeparrot)", "#e87ba4", "o"), "chinese": ("Chinese (Wikipedia)", "#008300", "s")}
FIELDS = ["domain", "budget_M", "run", "family", "status", "test_bpb", "minus_B", "minus_A",
          "old_tokenizer_share", "full_switch_step", "steps", "train_MB", "trainer_h", "gpu", "source"]


def read(folder):
    """One run: final test bpb (after pruning for E), exposure and time, from its log."""
    rows = [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]
    train = [r for r in rows if "train_bpb" in r]
    final = next(r for r in rows if "final_eval" in r)
    pruned = next((r["final_eval_pruned"] for r in rows if "final_eval_pruned" in r), None)
    scores = pruned or final["final_eval"]
    # Share of training sequences still in the GPT-2 tokenizer, from the logged steps
    # (one step in ten): 0 for a swap, 1 for A, about rho / 2 for a linear ramp.
    old_share = 1 - sum(r["frac_new"] for r in train) / len(train)
    switch = next((r["step"] for r in train if r["p_new"] >= 1), None)
    return dict(test_bpb=scores.get("new", scores.get("old")), old_tokenizer_share=old_share,
                full_switch_step=switch, steps=final["step"], train_MB=train[-1]["bytes_seen"] / 1e6,
                trainer_h=final["wall_s"] / 3600)


def collect():
    out = []
    for domain, budget, run, family, folder, gpu in RUNS:
        row = dict(domain=domain, budget_M=budget, run=run, family=family, gpu=gpu, source=f"results/{folder}")
        if (RESULTS / folder / "log.jsonl").exists():
            row |= read(RESULTS / folder) | dict(status="done")
        else:
            row |= dict(status="pending")
        out.append(row)
    for row in out:  # differences with A and B of the same domain and budget
        if row["status"] != "done":
            continue
        for ref, col in [("B FVT swap", "minus_B"), ("A keep GPT-2", "minus_A")]:
            base = next((r for r in out if (r["domain"], r["budget_M"], r["run"]) ==
                         (row["domain"], row["budget_M"], ref) and r["status"] == "done"), None)
            if base and base is not row:
                row[col] = row["test_bpb"] - base["test_bpb"]
    return out


def fmt(value, spec):
    return "" if value is None or value == "" else format(value, spec)


def write_tables(rows):
    with open(HERE / "final_runs.csv", "w", newline="\n") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in FIELDS} for r in rows)
    lines = ["# Final tables", "", "Generated by `build_final.py`; do not edit by hand. Test bpb on the 1,000 test",
             "documents, lower is better; E is scored after pruning. One seed per run.", ""]
    for domain in DOMAIN:
        for budget in sorted({r["budget_M"] for r in rows if r["domain"] == domain}):
            block = [r for r in rows if (r["domain"], r["budget_M"]) == (domain, budget)]
            lines += [f"## {DOMAIN[domain][0]}, {budget}M tokens", ""]
            if all(r["status"] == "pending" for r in block):
                lines += ["Pending: " + ", ".join(r["run"] for r in block) + ".", ""]
                continue
            lines += ["| Run | Test bpb | Minus B | Minus A | Old-tokenizer share | Text read | Trainer time | GPU |",
                      "|---|---:|---:|---:|---:|---:|---:|---|"]
            best = min(r["test_bpb"] for r in block if r["status"] == "done")
            for r in sorted(block, key=lambda r: r.get("test_bpb", 9)):
                if r["status"] != "done":
                    lines.append(f"| {r['run']} | pending | | | | | | |")
                    continue
                bpb = fmt(r["test_bpb"], ".4f")
                lines.append(f"| {r['run']} | {'**' + bpb + '**' if r['test_bpb'] == best else bpb} | "
                             f"{fmt(r.get('minus_B'), '+.4f')} | {fmt(r.get('minus_A'), '+.4f')} | "
                             f"{fmt(r['old_tokenizer_share'], '.0%')} | {fmt(r['train_MB'], '.0f')} MB | "
                             f"{fmt(r['trainer_h'], '.2f')} h | {r['gpu']} |")
            lines.append("")
    (HERE / "final_tables.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b0afaa")
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{name}.{ext}")
    plt.close(fig)


def plot_bpb(rows):
    """One panel per domain: test bpb of every 50M run, best at the top."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
    for ax, domain in zip(axes, DOMAIN):
        block = sorted((r for r in rows if (r["domain"], r["budget_M"], r["status"]) == (domain, 50, "done")),
                       key=lambda r: -r["test_bpb"])
        lo, hi = block[-1]["test_bpb"], block[0]["test_bpb"]
        pad = (hi - lo) * 0.08
        for y, r in enumerate(block):
            ax.plot([lo - pad, r["test_bpb"]], [y, y], color="#e6e5e0", lw=1, zorder=1)
            ax.scatter(r["test_bpb"], y, s=70, color=FAMILY[r["family"]][1], edgecolor="#fcfcfb", lw=1.5, zorder=3)
            ax.text(r["test_bpb"] + pad * 0.6, y, f"{r['test_bpb']:.4f}", va="center", fontsize=9, color="#0b0b0b")
        ax.set_yticks(range(len(block)), [r["run"] for r in block], fontsize=9)
        ax.set_xlim(lo - pad, hi + (hi - lo) * 0.25)
        ax.set_xlabel("Test bpb at 50M tokens (lower is better)")
        ax.set_title(DOMAIN[domain][0], fontsize=10)
        ax.grid(axis="x", color="#e6e5e0", lw=0.8)
        ax.tick_params(axis="y", length=0)
        style(ax)
    used = [f for f in FAMILY if any(r["family"] == f and r["budget_M"] == 50 and r["status"] == "done" for r in rows)]
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=FAMILY[f][1], label=FAMILY[f][0]) for f in used]
    fig.legend(handles=handles, loc="lower center", ncol=len(used), frameon=False, fontsize=8.5)
    fig.suptitle("The abrupt FVT swap (B) is the best run in both domains; no variant of E beats it", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "final_50m_bpb")


def plot_ramp(rows):
    """Cost of the ramp: bpb above B against the share of training left on GPT-2's tokenizer."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    for domain, (label, colour, marker) in DOMAIN.items():
        pts = sorted(((r["old_tokenizer_share"], r.get("minus_B", 0.0), r["run"]) for r in rows
                      if (r["domain"], r["budget_M"], r["status"]) == (domain, 50, "done")
                      and r["family"] in ("swap_fvt", "progressive")))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colour, lw=2, marker=marker, ms=7,
                markeredgecolor="#fcfcfb", markeredgewidth=1.5, label=label)
        for x, y, run in pts:
            if run.startswith("E") and x > 0.01:  # labels above the Chinese line, below the code line
                up = domain == "chinese"
                ax.annotate(run.removeprefix("E ").replace(" (E-fast)", ""), (x, y), textcoords="offset points",
                            xytext=(-8, 6) if up else (6, -12), ha="right" if up else "left",
                            fontsize=8, color="#52514e")
    ax.axhline(0, color="#b0afaa", lw=1)
    ax.annotate("B (abrupt swap), and E rho 0 on code", (0, 0), textcoords="offset points", xytext=(8, -14),
                fontsize=8, color="#52514e")
    ax.set_xlabel("Share of training sequences still in the GPT-2 tokenizer")
    ax.set_ylim(bottom=-0.012)
    ax.set_ylabel("Test bpb above B, same domain")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("The longer the model stays on the old tokenizer, the worse it ends (50M tokens)", fontsize=10.5)
    style(ax)
    fig.tight_layout()
    save(fig, "ramp_cost_50m")


def plot_budget(rows):
    """Test bpb against the token budget, for the runs that exist at two budgets or more."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
    used = []
    for ax, domain in zip(axes, DOMAIN):
        budgets = set()
        for run in SCALING:
            block = sorted((r for r in rows if (r["domain"], r["run"], r["status"]) == (domain, run, "done")),
                           key=lambda r: r["budget_M"])
            if len(block) < 2:
                continue
            family = block[0]["family"]
            used += [family] if family not in used else []
            xs, ys = [r["budget_M"] for r in block], [r["test_bpb"] for r in block]
            ax.plot(xs, ys, color=FAMILY[family][1], lw=2, marker="o", ms=7,
                    markeredgecolor="#fcfcfb", markeredgewidth=1.5)
            ax.annotate(f"{ys[-1]:.4f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(9, 0),
                        va="center", fontsize=9, color="#0b0b0b")
            budgets |= set(xs)
        ax.set_xscale("log")
        ax.set_xticks(sorted(budgets), [f"{b}M" for b in sorted(budgets)])
        ax.minorticks_off()
        ax.set_xlim(min(budgets) / 1.25, max(budgets) * 1.9)
        ax.set_xlabel("Token budget (log scale)")
        ax.set_ylabel("Test bpb (lower is better)")
        ax.set_title(DOMAIN[domain][0], fontsize=10)
        ax.grid(axis="y", color="#e6e5e0", lw=0.8)
        style(ax)
    names = {f: FAMILY[f][0] for f in used} | {"progressive": "E: progressive, rho 0.5"}
    handles = [plt.Line2D([], [], marker="o", lw=2, ms=7, color=FAMILY[f][1], label=names[f]) for f in used]
    fig.legend(handles=handles, loc="lower center", ncol=len(used), frameon=False, fontsize=8.5)
    fig.suptitle("From 50M to 200M tokens the FVT swap (B) keeps its lead over GPT-2's tokenizer (A), "
                 "and the gap widens", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "budget_scaling")


def main():
    rows = collect()
    write_tables(rows)
    plot_bpb(rows)
    plot_ramp(rows)
    plot_budget(rows)
    done = sum(r["status"] == "done" for r in rows)
    print(f"{done} runs read, {len(rows) - done} pending")


if __name__ == "__main__":
    main()
