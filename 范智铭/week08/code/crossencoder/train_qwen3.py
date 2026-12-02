# -*- coding: utf-8 -*-
"""
CrossEncoder 训练（Qwen3-Embedding-0.6B + LoRA）—— 实验 E4

与课程的差别：基座换成 Qwen3（decoder-only），
  两句拼接成 s1 + "\\n" + s2，取**末位 token** 的 hidden 接分类头（没有 [CLS]）。

用法：
  python crossencoder/train_qwen3.py
  python crossencoder/train_qwen3.py --train_file lcqmc/train_sample_30k.jsonl --tag lcqmc
"""
import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from common.log_utils import (TrainLogger, count_params, peak_gpu_mb,
                              reset_gpu_peak)
from common.qwen3_data import (CrossDataset, collate_cross, eval_crossencoder,
                               load_jsonl)
from common.qwen3_match import (build_crossencoder, build_tokenizer, find_model_dir,
                                load_crossencoder_adapter, save_crossencoder)

DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "outputs" / "checkpoints"
LOG_DIR = ROOT / "outputs" / "logs"


def train_epoch(model, loader, optimizer, scheduler, device, epoch, args, logger):
    model.train()
    total_loss, total_n, step = 0.0, 0, 0
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer.zero_grad(set_to_none=True)

    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(batch["input_ids"].to(device, non_blocking=True),
                           batch["attention_mask"].to(device, non_blocking=True))
            labels = batch["label"].to(device, non_blocking=True)
            loss = criterion(logits, labels) / args.grad_accum

        loss.backward()

        if (step + 1) % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * args.grad_accum * labels.size(0)
        total_n += labels.size(0)
        step += 1
        if step % args.log_every == 0:
            logger.log_step(epoch=epoch, step=step, loss=loss.item() * args.grad_accum,
                            lr=scheduler.get_last_lr()[0])

    if step % args.log_every != 0:
        logger.log_step(epoch=epoch, step=step, loss=loss.item() * args.grad_accum,
                        lr=scheduler.get_last_lr()[0])
    return total_loss / max(total_n, 1)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    method = f"crossencoder_qwen3{suffix}"
    logger = TrainLogger(method=method, args=args, root=ROOT, log_every=args.log_every)
    reset_gpu_peak()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = find_model_dir(extra_roots=[args.model_dir] if args.model_dir else None)
    tok = build_tokenizer(model_dir)
    print(f"设备 {device}  基座 {model_dir.name}  拼接符={args.sep!r}")

    train_rows = load_jsonl(DATA_DIR / args.train_file)
    val_rows = load_jsonl(DATA_DIR / args.val_file)
    print(f"训练 {len(train_rows)} 对 / 验证 {len(val_rows)} 对")

    train_ds = CrossDataset(rows=train_rows, tokenizer=tok,
                            max_length=args.max_length, sep=args.sep)
    val_ds = CrossDataset(rows=val_rows, tokenizer=tok,
                          max_length=args.max_length, sep=args.sep)
    # 同 BiEncoder：固定长度 + 关 pin_memory（防 host 内存被换页）
    collate = lambda b: collate_cross(b, tok.pad_token_id, args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=False,
                              collate_fn=collate, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                            num_workers=args.num_workers, pin_memory=False,
                            collate_fn=collate)

    model = build_crossencoder(model_dir, use_lora=True, r=args.lora_r,
                               alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                               gradient_checkpointing=bool(args.grad_ckpt)).to(device)
    logger.params = count_params(model)

    # 分类头是新建的，lr 放大（LoRA 每层都在改主干表示，头只需要更快跟上）
    head_params = list(model.classifier.parameters())
    lora_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and not n.startswith("classifier.")]
    optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr},
        {"params": head_params, "lr": args.lr * args.head_lr_mult},
    ], weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs // args.grad_accum
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps)
    print(f"总步数 {total_steps}")

    out_dir = CKPT_DIR / f"{method}_lora"
    best_f1, best_epoch = -1.0, 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device,
                                 epoch, args, logger)
        vm = eval_crossencoder(model, val_loader, device)
        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{args.epochs} | loss={train_loss:.4f} | "
              f"acc={vm['accuracy']:.4f} f1w={vm['f1']:.4f} f1pos={vm['f1_pos']:.4f} | "
              f"{elapsed:.0f}s")
        torch.cuda.empty_cache()          # 每 epoch 归还缓存
        logger.log_epoch(epoch=epoch, train_loss=train_loss, epoch_time_s=elapsed,
                         val_acc=vm["accuracy"], val_f1_weighted=vm["f1"],
                         val_f1_pos=vm["f1_pos"],
                         extra={"lr": scheduler.get_last_lr()[0]})

        if vm["f1"] > best_f1:
            best_f1, best_epoch = vm["f1"], epoch
            save_crossencoder(model, out_dir)
            print(f"  ✓ 最优 adapter+分类头已保存 → {out_dir}")

    print("\n加载最优 checkpoint 复评…")
    model = load_crossencoder_adapter(model_dir, out_dir).to(device)
    vm = eval_crossencoder(model, val_loader, device)
    print(f"最优 epoch={best_epoch} | acc={vm['accuracy']:.4f} "
          f"f1w={vm['f1']:.4f} f1pos={vm['f1_pos']:.4f}")

    logger.finalize(
        train_elapsed_s=round(sum(r["epoch_time_s"] for r in logger.epochs), 1),
        best_epoch=best_epoch, best_val_f1=round(best_f1, 4),
        ckpt=str(out_dir), peak_gpu_mb=peak_gpu_mb(),
    )
    print(f"完成。日志 → {LOG_DIR}")
    return 0


def parse_args():
    p = argparse.ArgumentParser(description="CrossEncoder 训练（Qwen3 + LoRA）")
    p.add_argument("--model_dir", default="")
    p.add_argument("--train_file", default="afqmc/train.jsonl")
    p.add_argument("--val_file", default="afqmc/validation.jsonl")
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--head_lr_mult", type=float, default=5.0)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--sep", default="\n")
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--grad_ckpt", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--tag", default="")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(main())
