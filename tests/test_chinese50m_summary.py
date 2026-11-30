"""CPU-only checks of measured publication inputs, budget and schedule claims."""
import copy
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("chinese_summary", ROOT / "scripts/summarize_chinese50m.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def test_verified_endpoints_and_equal_budget():
    rows, schedules, inputs, issues = summary.collect(ROOT)
    values = {r["condition"]: r for r in rows}
    assert values["A"]["final_test_bpb"] == 1.956646544093831
    assert values["B"]["final_test_bpb"] == 1.6927550811912
    assert values["E-linear"]["final_test_bpb"] == 1.7634908576156905
    assert values["E-fast"]["final_test_bpb"] == 1.7054573602424334
    assert values["E-adaptive"]["final_test_bpb"] == 1.7951582401533395
    assert {r["actual_tokens"] for r in rows} == {49_938_432}
    assert {r["exposure_tokens"] for r in rows} == {49_872_896}
    assert all(r["final_training_bytes"] is None for r in rows)
    assert values["E-fast"]["bytes_seen_at_exposure_tokens"] == 212_709_568
    assert values["E-linear"]["bytes_seen_at_exposure_tokens"] == 182_941_686
    assert schedules["E-linear"].index(1.) == 381
    assert schedules["E-fast"].index(1.) == 77
    assert schedules["E-adaptive"].index(1.) == 572
    assert values["E-adaptive"]["bytes_seen_at_exposure_tokens"] == 168_509_110
    assert all((ROOT / p).exists() for p in inputs)
    assert bool(issues) == ("E-adaptive" not in values)


@pytest.mark.parametrize("corruption", ["missing_pruning", "incomplete_budget", "disabled_dropout", "wrong_tokens"])
def test_invalid_evidence_is_rejected(tmp_path, corruption):
    dest = tmp_path / summary.FAST
    shutil.copytree(ROOT / summary.FAST, dest)
    rows = summary.read_log(dest / "log.jsonl")
    if corruption == "missing_pruning":
        rows = [r for r in rows if "final_eval_pruned" not in r]
    elif corruption == "incomplete_budget":
        next(r for r in rows if "final_eval" in r)["step"] = 2
    elif corruption == "disabled_dropout":
        next(r for r in rows if "train_bpb" in r)["model_training"] = False
    else:
        next(r for r in rows if "train_bpb" in r)["tokens"] = 1
    (dest / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError):
        summary.summarize_run(tmp_path, summary.FAST, "E-fast", pruned=True)


def test_missing_adaptive_result_is_explicit(tmp_path):
    for path in (summary.BASELINE, summary.FAST, Path("configs")):
        shutil.copytree(ROOT / path, tmp_path / path)
    rows, schedules, inputs, issues = summary.collect(tmp_path)
    assert len(rows) == 4 and issues
    assert "E-adaptive" not in schedules
    assert all("smoke" not in str(p) for p in inputs)


def test_adaptive_replay_uses_validation_and_rejects_kd():
    # Synthetic schedule fixture only. No synthetic quality score is published.
    cfg = dict(adaptive_enabled=True, kd_weight=0., adaptive_margin=.05,
               adaptive_patience=2, adaptive_increment=.2, adaptive_deadline_fraction=.75)
    events = [{"teacher_validation_bpb": 3., "teacher_frozen": True, "adaptive_deadline": 572}]
    expected = {100: 100 / 572, 200: 200 / 572 + .2, 300: 200 / 572 + .2,
                400: 400 / 572 + .2, 500: 400 / 572 + .2, 600: 1., 700: 1.}
    for step in range(100, summary.STEPS, 100):
        events.append(dict(step=step, eval={"new": 2.}, adaptive_decision=dict(
            passed=True, streak=0 if step % 200 == 0 else 1, p_new=expected[step],
            teacher_bpb=3., threshold=3.05, deadline=572)))
    values = summary.replay_adaptive(cfg, events)
    assert values[0] == 0 and values.index(1.) == 572
    assert values[200] == pytest.approx(200 / 572 + .2)
    assert values[400] == pytest.approx(400 / 572 + .2)
    assert all(a <= b for a, b in zip(values, values[1:]))
    with pytest.raises(ValueError, match="without KD"):
        summary.replay_adaptive(cfg | {"kd_weight": .1}, events)
    broken = copy.deepcopy(events)
    broken[1]["adaptive_decision"]["passed"] = False
    with pytest.raises(ValueError, match="criterion event"):
        summary.replay_adaptive(cfg, broken)
