import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from toksw.data import encode_corpus
from toksw.warmup import freeze_for_warmup, unfreeze, warmup_trainable


def tiny():
    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(vocab_size=50, n_positions=16, n_embd=8, n_layer=2, n_head=2))


def step(model, opt):
    x = torch.randint(0, 50, (2, 8))
    model(input_ids=x, labels=x).loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)


def test_embeddings_always_train_and_body_mostly_frozen():
    model = tiny()
    assert warmup_trainable("transformer.wte.weight")
    frozen = freeze_for_warmup(model)
    assert "transformer.wte.weight" not in frozen
    assert any(n.startswith("transformer.h.0.attn") for n in frozen)


def test_frozen_params_do_not_move_and_resume_after_unfreeze():
    model = tiny()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    frozen = set(freeze_for_warmup(model))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    step(model, opt)
    for n, p in model.named_parameters():
        moved = not torch.equal(p, before[n])
        assert moved == (n not in frozen), n
    # The tied head follows the embedding matrix.
    assert model.lm_head.weight is model.transformer.wte.weight

    unfreeze(model)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    step(model, opt)
    assert all(not torch.equal(p, before[n]) for n, p in model.named_parameters())


def test_train_cli_runs_the_warmup_then_unfreezes(tmp_path, corpus, old_tok, new_tok):
    root = Path(__file__).resolve().parents[1]
    base = tmp_path / "base"
    GPT2LMHeadModel(GPT2Config(vocab_size=old_tok.get_vocab_size(), n_positions=32, n_embd=16,
                               n_layer=1, n_head=2)).save_pretrained(base)
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old_tok.save(str(old)); new_tok.save(str(new))
    raw = tmp_path / "raw/code"; raw.mkdir(parents=True)
    for split in ["validation", "test"]:
        (raw / f"{split}.jsonl").write_text(json.dumps(dict(text=f"{split} text")) + "\n")
    for name, tok in [("old", old_tok), ("new", new_tok)]:
        encode_corpus(tok, corpus, tmp_path / "tokens/code" / name)
    env = os.environ | dict(PYTHONPATH=str(root / "src"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                            OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")

    def train(condition, warm_tokens):
        cmd = [sys.executable, "scripts/train.py", f"configs/train/{condition}.yaml",
               f"base_model={base}", f"old_tokenizer={old}", f"new_tokenizer={new}", "old_name=old",
               "new_name=new", f"raw_dir={tmp_path / 'raw'}", f"tokens_dir={tmp_path / 'tokens'}",
               f"out={tmp_path / 'runs'}", f"run_name={condition}_w{warm_tokens}", "token_budget=128",
               "block_size=32", "micro_batch=1", "grad_accum=1", "eval_every=100", "eval_docs=1",
               "eval_batch=1", "eval_split=validation", "log_every=1", f"embed_warmup_tokens={warm_tokens}"]
        return subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=180)

    done = train("B_swap_fvt", 64)  # 4 steps of 32 tokens, the first 2 embeddings only
    assert done.returncode == 0, done.stderr
    assert "[embed warm-up] 2 steps" in done.stdout
    rows = [json.loads(l) for l in (tmp_path / "runs/B_swap_fvt_w64_0M/log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows if r.get("embed_warmup_done")] == [2]
    assert any("final_eval" in r for r in rows)

    refused = train("A_keep", 64)
    assert refused.returncode and "needs a new tokenizer" in refused.stderr
