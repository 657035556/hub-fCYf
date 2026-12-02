# -*- coding: utf-8 -*-
"""
单步耗时分解：数据 / 前向 / 反向 / 优化器 各占多少

背景：全量训练时 20 分钟没跑完 50 步（steps.jsonl 空），而冒烟测试单步 533 ms。
差 40 倍，必须定位是 CPU 数据管道、显存分配器，还是别的原因。

用法：
  python code/common/profile_step.py
  python code/common/profile_step.py --fixed_pad 1      # 固定长度 padding
  python code/common/profile_step.py --no_pin 1         # 关掉 pin_memory
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import torch
from torch.utils.data import DataLoader

from common.qwen3_match import build_biencoder, build_tokenizer, find_model_dir
from common.qwen3_data import PairDataset, collate_pairs, load_jsonl

AFQMC_TRAIN = ROOT / "code" / "data" / "afqmc" / "train.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_length", type=int, default=64)
    ap.add_argument("--fixed_pad", type=int, default=0)
    ap.add_argument("--no_pin", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=0)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    md = find_model_dir()
    tok = build_tokenizer(md)
    rows = load_jsonl(AFQMC_TRAIN)

    if args.fixed_pad:
        # 固定长度：所有样本 pad 到 max_length，显存分配形状每步一致
        tok.padding_side = "left"
        class FixedDS(PairDataset):
            def __getitem__(self, i):
                r = self.rows[i]
                a = self.tok(r["sentence1"], truncation=True, max_length=self.max_length,
                             padding="max_length")["input_ids"]
                b = self.tok(r["sentence2"], truncation=True, max_length=self.max_length,
                             padding="max_length")["input_ids"]
                return {"a_ids": a, "b_ids": b, "label": int(r["label"])}
        ds = FixedDS(rows=rows, tokenizer=tok, max_length=args.max_length)
        collate = lambda bt: {
            "input_ids_a": torch.tensor([x["a_ids"] for x in bt]),
            "attention_mask_a": torch.tensor([[1 if t != tok.pad_token_id else 0
                                               for t in x["a_ids"]] for x in bt]),
            "input_ids_b": torch.tensor([x["b_ids"] for x in bt]),
            "attention_mask_b": torch.tensor([[1 if t != tok.pad_token_id else 0
                                               for t in x["b_ids"]] for x in bt]),
            "label": torch.tensor([x["label"] for x in bt]),
        }
    else:
        ds = PairDataset(rows=rows, tokenizer=tok, max_length=args.max_length)
        collate = lambda bt: collate_pairs(bt, tok.pad_token_id)

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers,
                    pin_memory=not args.no_pin, collate_fn=collate, drop_last=True)

    model = build_biencoder(md, use_lora=True).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    lossf = torch.nn.CosineEmbeddingLoss(margin=0.3)

    print(f"\n配置: bs={args.batch_size} len={args.max_length} "
          f"fixed_pad={bool(args.fixed_pad)} pin={not args.no_pin} "
          f"workers={args.num_workers}")
    print(f"{'步':>3} {'数据ms':>8} {'前向ms':>8} {'反向ms':>8} {'优化ms':>8} {'合计ms':>8}")

    it = iter(dl)
    for step in range(args.steps):
        t0 = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)
        t1 = time.perf_counter()

        a = {"input_ids": batch["input_ids_a"].to(device, non_blocking=True),
             "attention_mask": batch["attention_mask_a"].to(device, non_blocking=True)}
        b = {"input_ids": batch["input_ids_b"].to(device, non_blocking=True),
             "attention_mask": batch["attention_mask_b"].to(device, non_blocking=True)}
        y = batch["label"].to(device, non_blocking=True).float() * 2 - 1

        torch.cuda.synchronize()
        t2 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ea, eb = model(a, b)
            loss = lossf(ea, eb, y)
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        loss.backward()
        torch.cuda.synchronize()
        t4 = time.perf_counter()

        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t5 = time.perf_counter()

        print(f"{step:>3} {(t1-t0)*1000:>8.1f} {(t3-t2)*1000:>8.1f} "
              f"{(t4-t3)*1000:>8.1f} {(t5-t4)*1000:>8.1f} {(t5-t0)*1000:>8.1f}")

    print(f"\n峰值显存 {torch.cuda.max_memory_allocated()/1024**2:.0f} MiB")
    print(f"分配器: reserved={torch.cuda.memory_reserved()/1024**2:.0f} MiB "
          f"allocated={torch.cuda.memory_allocated()/1024**2:.0f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
