# -*- coding: utf-8 -*-
"""
训练可行性冒烟测试：一次前向 + 反向，量出「单步耗时 / 峰值显存」

为什么先做这一步（而不是直接写完整训练脚本）：
  8 GB 显存 + 0.6B 模型是硬约束。如果 batch 32 / len 64 跑不动，
  整个实验设计（epoch 数、batch、是否 gradient checkpointing）都要改，
  先花 1 分钟量清楚，比写完 600 行训练脚本再发现 OOM 划算。

用法：python code/common/smoke_train.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.qwen3_match import (build_tokenizer, build_biencoder, build_crossencoder,
                                find_model_dir)
from common.qwen3_data import (PairDataset, CrossDataset, collate_pairs, collate_cross,
                               load_jsonl)

AFQMC_TRAIN = ROOT / "code" / "data" / "afqmc" / "train.jsonl"


def measure(fn, warmup=1, steps=3, tag=""):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(steps):
        fn()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / steps
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    print(f"[{tag}] 单步 {dt * 1000:.0f} ms   峰值显存 {peak:.0f} MiB")
    return dt, peak


def main():
    md = find_model_dir()
    tok = build_tokenizer(md)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rows = load_jsonl(AFQMC_TRAIN)[:128]
    print(f"样本 {len(rows)} 条，模型 {md.name}")

    # ── BiEncoder ────────────────────────────────────────────────────────
    bs, ml = 32, 64
    ds = PairDataset(rows=rows, tokenizer=tok, max_length=ml)
    dl = DataLoader(ds, batch_size=bs, shuffle=True,
                    collate_fn=lambda b: collate_pairs(b, tok.pad_token_id))

    model = build_biencoder(md, use_lora=True, r=16, alpha=32).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    lossf = torch.nn.CosineEmbeddingLoss(margin=0.3)

    def step_bi():
        a = {"input_ids": batch_bi["input_ids_a"].to(device),
             "attention_mask": batch_bi["attention_mask_a"].to(device)}
        b = {"input_ids": batch_bi["input_ids_b"].to(device),
             "attention_mask": batch_bi["attention_mask_b"].to(device)}
        ea, eb = model(a, b)
        y = batch_bi["label"].to(device).float() * 2 - 1        # 0/1 → -1/+1
        loss = lossf(ea, eb, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.item()

    batch_bi = next(iter(dl))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = step_bi()
        print(f"BiEncoder 首步 loss={loss:.4f}")
        measure(step_bi, tag=f"BiEncoder bs={bs} len={ml} (bf16 autocast)")
    del model
    torch.cuda.empty_cache()

    # ── CrossEncoder ─────────────────────────────────────────────────────
    bs2, ml2 = 16, 128
    ds2 = CrossDataset(rows=rows, tokenizer=tok, max_length=ml2)
    dl2 = DataLoader(ds2, batch_size=bs2, shuffle=True,
                     collate_fn=lambda b: collate_cross(b, tok.pad_token_id))
    model2 = build_crossencoder(md, use_lora=True, r=16, alpha=32).to(device)
    opt2 = torch.optim.AdamW([p for p in model2.parameters() if p.requires_grad], lr=2e-4)
    ce = torch.nn.CrossEntropyLoss()

    def step_cross():
        logits = model2(batch_cross["input_ids"].to(device),
                        batch_cross["attention_mask"].to(device))
        loss = ce(logits, batch_cross["label"].to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model2.parameters() if p.requires_grad], 1.0)
        opt2.step()
        opt2.zero_grad(set_to_none=True)
        return loss.item()

    batch_cross = next(iter(dl2))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        print(f"CrossEncoder 首步 loss={step_cross():.4f}")
        measure(step_cross, tag=f"CrossEncoder bs={bs2} len={ml2} (bf16 autocast)")

    print("SMOKE OK")


if __name__ == "__main__":
    main()
