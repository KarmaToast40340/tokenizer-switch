"""E-fast configuration and an offline, CPU-only tiny trainer smoke."""
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

from toksw.schedule import p_new
from toksw.utils import load_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/train/E_fast_zh.yaml'


def test_fast_and_existing_linear_transition_boundaries():
    fast = load_config(CONFIG)
    linear = load_config(ROOT / 'configs/train/E_progressive.yaml')
    batch_tokens = fast['block_size'] * fast['micro_batch'] * fast['grad_accum']
    steps = fast['token_budget'] // batch_tokens
    assert steps == 762 and batch_tokens == 65536
    assert steps * batch_tokens == 49_938_432
    assert p_new(0, steps, fast['rho']) == 0
    assert p_new(76, steps, fast['rho']) == pytest.approx(76 / 76.2)
    fast_ps = [p_new(s, steps, fast['rho']) for s in range(steps)]
    assert fast_ps.index(1.) == 77
    assert fast_ps[77:] == [1.] * (762 - 77)
    assert fast_ps == sorted(fast_ps)
    assert linear['rho'] == .5
    linear_ps = [p_new(s, steps, linear['rho']) for s in range(steps)]
    assert linear_ps.index(1.) == 381
    assert linear_ps[380] == pytest.approx(380 / 381)
    assert load_config(ROOT / 'configs/train/E_progressive.yaml', ['rho=0.1'])['rho'] == .1


def test_fast_matches_verified_chinese_protocol_except_rho_and_output():
    # Use the frozen corrected-launch protocol as the independent reference.
    spec = importlib.util.spec_from_file_location('corrected_protocol', ROOT / 'cluster/corrected_chinese.py')
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    args = protocol.train_args('E_progressive', 'baseline', 50_000_000,
                              'data/raw', 'runs', Path('.'), 'reference')
    baseline = load_config(ROOT / args[0], args[1:])
    fast = load_config(CONFIG)
    metadata = {'rho', 'out', 'run_name', 'account', 'commit', 'gpu_profile', 'training_protocol'}
    path_keys = {'base_model', 'old_tokenizer', 'new_tokenizer', 'tokens_dir', 'raw_dir'}
    for key in (baseline.keys() | fast.keys()) - metadata:
        a, b = baseline[key], fast[key]
        assert (Path(a) == Path(b)) if key in path_keys else (a == b), key
    assert fast['rho'] == .1 and fast['condition'] == 'progressive' and fast['init'] == 'fvt'
    assert not {'adaptive_enabled', 'kd_weight', 'teacher_model'} & fast.keys()
    assert fast['out'] == 'runs/chinese_efast_rho01_v1'
    assert fast['run_name'] == 'E_fast_zh_rho01_dropout01'
    launcher = (ROOT / 'cluster/e_fast_zh50.sbatch').read_text()
    assert 'cluster/text_only.py scripts/train.py configs/train/E_fast_zh.yaml' in launcher
    assert f"{fast['out']}/{fast['run_name']}_50M" in launcher


def test_fast_cpu_cli_training_evaluation_pruning_and_no_overwrite(tmp_path, corpus, old_tok, new_tok):
    from transformers import GPT2Config, GPT2LMHeadModel
    from toksw.data import encode_corpus

    base = tmp_path / 'tiny_base'
    GPT2LMHeadModel(GPT2Config(vocab_size=old_tok.get_vocab_size(), n_positions=32,
        n_embd=16, n_layer=1, n_head=2)).save_pretrained(base)
    old, new = tmp_path / 'old.json', tmp_path / 'new.json'
    old_tok.save(str(old))
    new_tok.save(str(new))
    raw = tmp_path / 'raw/wiki_zh'
    raw.mkdir(parents=True)
    # Every smoke evaluation uses the same tiny validation surrogate.
    for split in ['validation', 'test']:
        (raw / f'{split}.jsonl').write_text(json.dumps({'text': '中文 abc CPU fixture only'}) + '\n')
    for name, tok in [('old', old_tok), ('new', new_tok)]:
        encode_corpus(tok, corpus, tmp_path / 'tokens/wiki_zh' / name)
    env = os.environ | dict(PYTHONPATH=str(ROOT / 'src'), CUDA_VISIBLE_DEVICES='',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
        OMP_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    command = [sys.executable, 'scripts/train.py', str(CONFIG), f'base_model={base}',
        f'old_tokenizer={old}', f'new_tokenizer={new}', 'old_name=old', 'new_name=new',
        f'raw_dir={tmp_path / "raw"}', f'tokens_dir={tmp_path / "tokens"}',
        f'out={tmp_path / "runs"}', 'block_size=32', 'micro_batch=1', 'grad_accum=1',
        'token_budget=128', 'eval_docs=1', 'eval_every=1', 'log_every=1']
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'device=cpu' in result.stdout
    run = tmp_path / 'runs/E_fast_zh_rho01_dropout01_0M'
    rows = [json.loads(s) for s in (run / 'log.jsonl').read_text().splitlines()]
    train = [r for r in rows if 'train_loss' in r]
    assert [r['p_new'] for r in train] == [0., 1., 1., 1.]
    assert train[-1]['tokens'] == 128
    assert all(r['model_training'] and r['grad_norm'] > 0 and math.isfinite(r['train_loss']) for r in train)
    evaluations = [r for r in rows if any(k in r for k in ['eval', 'final_eval', 'final_eval_pruned'])]
    assert all(r['model_training_after_eval'] for r in evaluations)
    assert any('final_eval_pruned' in r for r in rows)
    checkpoint = run / 'model/model.safetensors'
    assert sum(p.stat().st_size for p in (run / 'model').iterdir()) < 100_000
    assert json.loads((run / 'model/config.json').read_text())['vocab_size'] == new_tok.get_vocab_size()
    before = checkpoint.read_bytes()
    retry = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
    assert retry.returncode != 0 and 'FileExistsError' in retry.stderr
    assert checkpoint.read_bytes() == before
