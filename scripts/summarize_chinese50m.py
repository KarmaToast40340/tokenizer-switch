"""Verify small Chinese 50M results and render final comparison figures on CPU.

Reuses the corrected A/B/E files already on main. No model loading or training.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path

from toksw.schedule import p_new
from toksw.utils import load_config

BASELINE = Path("results/chinese766353_corrected_dropout01")
FAST = Path("results/chinese_efast_rho01_v1/E-fast")
ADAPTIVE = Path("results/chinese_teacher_adaptive_50m")
OUT = Path("results/chinese50m_final")
STEPS = 762
BATCH_TOKENS = 65_536
EXPOSURE_TOKENS = 49_872_896
COLORS = ["#3568a6", "#d9842e", "#3d9178", "#8755a5", "#c65353"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_log(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def one(rows, key):
    matches = [r for r in rows if key in r]
    require(len(matches) == 1, f"Expected exactly one {key} event")
    return matches[0]


def summarize_run(root, path, label, encoding="new", pruned=False):
    cfg = read_json(root / path / "config.json")
    log = read_log(root / path / "log.jsonl")
    batch = cfg["block_size"] * cfg["micro_batch"] * cfg["grad_accum"]
    require(batch == BATCH_TOKENS, f"{label}: different tokens per update")
    final = one(log, "final_eval")
    endpoint = one(log, "final_eval_pruned") if pruned else final
    require(final["step"] == endpoint["step"] == STEPS, f"{label}: incomplete budget")
    require(final.get("training_mode_checks") == STEPS, f"{label}: incomplete mode checks")
    require(final.get("final_split", "test") == "test", f"{label}: smoke/validation endpoint")
    key = "final_eval_pruned" if pruned else "final_eval"
    score = endpoint[key][encoding]
    require(math.isfinite(score) and score > 0, f"{label}: invalid final bpb")
    train = [r for r in log if "train_bpb" in r]
    require([r["step"] for r in train] == list(range(0, STEPS, 10)), f"{label}: missing training events")
    for row in train:
        require(row.get("model_training") is True, f"{label}: dropout-disabled log")
        require(row["tokens"] == (row["step"] + 1) * batch, f"{label}: invalid token accounting")
        require(all(math.isfinite(row[k]) for k in ("train_bpb", "train_loss", "grad_norm", "lr")),
                f"{label}: nonfinite training value")
    for row in log:
        for metric in ("eval", "final_eval", "final_eval_pruned"):
            if metric in row:
                require(row.get("model_training_after_eval") is True, f"{label}: evaluation mode not restored")
                require(all(math.isfinite(v) for v in row[metric].values()), f"{label}: nonfinite evaluation")
    exposure = [r for r in train if r["tokens"] == EXPOSURE_TOKENS]
    require(len(exposure) == 1, f"{label}: missing matched exposure point")
    wall_s = final["wall_s"]
    require(math.isfinite(wall_s) and wall_s > 0, f"{label}: invalid trainer time")
    result = dict(condition=label, final_test_bpb=score, actual_tokens=STEPS * batch,
                  trainer_hours=wall_s / 3600, exposure_tokens=EXPOSURE_TOKENS,
                  bytes_seen_at_exposure_tokens=exposure[0]["bytes_seen"],
                  final_training_bytes=None, source_log=str(path / "log.jsonl"))
    return result, cfg, log


def replay_adaptive(cfg, log):
    """Replay the declared rule from validation events; never optimize a model."""
    require(cfg.get("adaptive_enabled") is True and cfg.get("kd_weight") == 0,
            "E-adaptive must be teacher-guided scheduling without KD")
    teacher_event = one(log, "teacher_validation_bpb")
    teacher = teacher_event["teacher_validation_bpb"]
    require(math.isfinite(teacher) and teacher_event.get("teacher_frozen") is True,
            "Missing finite frozen-teacher evidence")
    margin, patience = cfg["adaptive_margin"], cfg["adaptive_patience"]
    increment = cfg["adaptive_increment"]
    deadline = min(STEPS - 1, math.ceil(STEPS * cfg["adaptive_deadline_fraction"]))
    require(teacher_event.get("adaptive_deadline") == deadline, "Teacher deadline mismatch")
    checks = {r["step"]: r for r in log if r.get("adaptive_decision") is not None}
    require(sorted(checks) == list(range(100, STEPS, 100)), "Missing adaptive validation decisions")
    values, value, streak = [], 0., 0
    for step in range(STEPS):
        value = max(value, min(1., step / deadline))
        if step in checks:
            row = checks[step]
            passed = row["eval"]["new"] <= teacher + margin
            streak = streak + 1 if passed else 0
            if streak >= patience:
                value = min(1., value + increment)
                streak = 0
            decision = row["adaptive_decision"]
            require(decision["teacher_bpb"] == teacher and decision["threshold"] == teacher + margin
                    and decision["deadline"] == deadline, "Teacher threshold/deadline mismatch")
            require(decision["passed"] == passed and decision["streak"] == streak,
                    "Adaptive criterion event disagrees with declared rule")
            require(abs(decision["p_new"] - value) < 1e-12, "Adaptive probability event mismatch")
        values.append(value)
    for row in log:
        if "train_bpb" in row:
            require(abs(row["p_new"] - values[row["step"]]) < 1e-12, "Adaptive training probability mismatch")
    return values


def collect(root):
    rows, inputs, schedules = [], [], {}
    published = {r["condition"]: r for r in read_json(root / BASELINE / "verification.json")["cases"]}
    inputs.append(BASELINE / "verification.json")
    for label, letter, enc, prune in [("A", "A", "old", False), ("B", "B", "new", False),
                                      ("E-linear", "E", "new", True)]:
        path = BASELINE / letter
        result, cfg, log = summarize_run(root, path, label, enc, prune)
        require(result["final_test_bpb"] == published[letter]["test_bpb"], f"{label}: published score mismatch")
        rows.append(result)
        inputs.extend([path / "config.json", path / "log.jsonl"])
        if label == "E-linear":
            schedules[label] = [p_new(s, STEPS, .5) for s in range(STEPS)]
            for r in log:
                if "train_bpb" in r:
                    require(abs(r["p_new"] - schedules[label][r["step"]]) < 1e-12, "E-linear schedule mismatch")
    result, cfg, log = summarize_run(root, FAST, "E-fast", pruned=True)
    require(cfg == load_config(root / "configs/train/E_fast_zh.yaml"), "E-fast resolved configuration mismatch")
    require(result["final_test_bpb"] == 1.7054573602424334, "E-fast pruned score differs from verified report")
    schedules["E-fast"] = [p_new(s, STEPS, cfg["rho"]) for s in range(STEPS)]
    for r in log:
        if "train_bpb" in r:
            require(abs(r["p_new"] - schedules["E-fast"][r["step"]]) < 1e-12, "E-fast schedule mismatch")
    rows.append(result)
    inputs.extend([FAST / "config.json", FAST / "log.jsonl"])
    issues = []
    if (root / ADAPTIVE / "log.jsonl").exists():
        result, adaptive_cfg, log = summarize_run(root, ADAPTIVE, "E-adaptive", pruned=True)
        excluded = {"rho", "out", "run_name"}
        for key in cfg.keys() - excluded:
            require(adaptive_cfg.get(key) == cfg[key], f"Adaptive shared training protocol differs: {key}")
        expected_adaptive = dict(adaptive_enabled=True, kd_weight=0., adaptive_margin=.05,
                                 adaptive_patience=2, adaptive_increment=.2, adaptive_deadline_fraction=.75)
        require(all(adaptive_cfg.get(k) == v for k, v in expected_adaptive.items()),
                "Adaptive hyperparameters differ from declared policy")
        for r in log:
            if "train_bpb" in r:
                require(r.get("kd_loss") == 0 and r.get("kd_boundaries") == 0
                        and r.get("total_loss") == r["train_loss"], "Adaptive log contains KD loss")
        require(one(log, "final_eval").get("actual_tokens") == STEPS * BATCH_TOKENS,
                "Adaptive final actual-token count mismatch")
        schedules["E-adaptive"] = replay_adaptive(adaptive_cfg, log)
        rows.append(result)
        inputs.extend([ADAPTIVE / "config.json", ADAPTIVE / "log.jsonl"])
        stdout_path = ADAPTIVE / "ts_adaptive50_829418.out"
        if (root / stdout_path).exists():
            stdout = (root / stdout_path).read_text()
            for prefix, event in [("[final] ", "final_eval"), ("[final pruned] ", "final_eval_pruned")]:
                lines = [s for s in stdout.splitlines() if s.startswith(prefix)]
                require(len(lines) == 1 and ast.literal_eval(lines[0][len(prefix):]) == one(log, event)[event],
                        "Adaptive stdout/log endpoint mismatch")
            inputs.append(stdout_path)
        if (root / ADAPTIVE / "provenance.json").exists():
            inputs.append(ADAPTIVE / "provenance.json")
        if (root / ADAPTIVE / "completed.json").exists():
            completed = read_json(root / ADAPTIVE / "completed.json")
            require(completed["purpose"] == "research" and completed["final_split"] == "test",
                    "Adaptive completion describes a smoke run")
            require(completed["actual_tokens"] == STEPS * BATCH_TOKENS and completed["kd_weight"] == 0,
                    "Adaptive completion budget/KD mismatch")
            inputs.append(ADAPTIVE / "completed.json")
    else:
        issues.append("Completed E-adaptive config/log unavailable; no adaptive quality score or observed schedule claimed.")
    return rows, schedules, inputs, issues


def figures(rows, schedules, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for i, row in enumerate(rows):
        ax.bar(i, row["final_test_bpb"], color=COLORS[i])
        ax.text(i, row["final_test_bpb"] + .025, f"{row['final_test_bpb']:.7f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(rows)), [r["condition"] for r in rows])
    ax.set_ylim(0, max(r["final_test_bpb"] for r in rows) * 1.18)
    ax.set_ylabel("Final test bits per UTF-8 byte (lower is better)")
    ax.set_title("Chinese 50M: tokenizer switching\n49,938,432 actual tokens; dropout 0.1; one seed")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.supxlabel("20 MB tokenizer pilot fits. Progressive scores are post-pruning; no new checkpoint evaluation.", fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"test_bpb.{ext}", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for name, values in schedules.items():
        color = COLORS[["A", "B", "E-linear", "E-fast", "E-adaptive"].index(name)]
        ax.plot(range(STEPS), values, label=name, color=color)
        if name == "E-adaptive":
            steps = list(range(100, STEPS, 100))
            ax.scatter(steps, [values[s] for s in steps], color=color, s=22,
                       marker="o", label="Adaptive validation checks", zorder=3)
    ax.set_xlabel("Optimizer update index (0–761)")
    ax.set_ylabel("Probability of new-tokenizer sequences")
    ax.set_ylim(-.02, 1.06)
    subtitle = "Linear rho 0.5 / fast rho 0.1" + (" / validation-guided adaptive" if "E-adaptive" in schedules else "")
    ax.set_title("Chinese 50M: transition schedules\n" + subtitle)
    ax.legend()
    ax.grid(alpha=.2)
    fig.supxlabel("Schedules reconstructed from the declared rule and checked against logged probabilities.\n"
                  "Adaptive markers show completed-run validation decisions; no test-based switching.", fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"transition_schedule.{ext}", dpi=180)
    plt.close(fig)


def build(root):
    root = Path(root)
    rows, schedules, inputs, issues = collect(root)
    out = root / OUT
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    figures(rows, schedules, out)
    inputs.extend([Path("configs/train/E_fast_zh.yaml"), Path("configs/train/E_progressive.yaml"),
                   Path("configs/train/base.yaml"), Path("scripts/summarize_chinese50m.py"),
                   Path("src/toksw/schedule.py"), Path("src/toksw/utils.py")])
    report = dict(status="verified" if not issues else "incomplete", results=rows, issues=issues,
                  independent_new_checkpoint_evaluation=False, gpu_jobs_launched=False,
                  inputs={str(p): hashlib.sha256((root / p).read_bytes()).hexdigest() for p in inputs},
                  first_all_new_update={name: values.index(1.) for name, values in schedules.items()},
                  outputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(out.iterdir()) if p.suffix in (".png", ".pdf", ".csv")},
                  note="Byte exposure is compared at the same last logged 49,872,896 tokens, not the final budget. "
                       "Epoch-equivalent labels do not establish full corpus passes; these runs are token-budgeted.")
    if "E-adaptive" in schedules:
        log = read_log(root / ADAPTIVE / "log.jsonl")
        report["adaptive_gate"] = dict(teacher=one(log, "teacher_validation_bpb"),
            validation_events=[r for r in log if r.get("adaptive_decision") is not None],
            no_kd_loss=True, kd_weight=0., passed_checks=sum(r["adaptive_decision"]["passed"]
                for r in log if r.get("adaptive_decision") is not None))
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {len(rows)} measured endpoints; {len(issues)} open evidence issue(s) -> {out}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    build(args.root)
