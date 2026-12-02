# -*- coding: utf-8 -*-
"""
BiEncoder 训练（Qwen3-Embedding-0.6B + LoRA）—— 实验 E2(Cosine) / E3(Triplet)

与课程 `biencoder/train.py` 的关系：
  流程、日志三件套、阈值口径、checkpoint 选优逻辑完全沿用；只换三样：
    ① 基座：BertModel → Qwen3（decoder-only，last-token 池化）
    ② 训练方式：全参微调 → 冻结主干 + LoRA
    ③ Triplet 的负例：预先随机配 → **batch 内难负例**

用法：
  python biencoder/train_qwen3.py --loss cosine
  python biencoder/train_qwen3.py --loss triplet
"""
import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # code/
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from common.log_utils import (TrainLogger, count_params, peak_gpu_mb,
                              reset_gpu_peak)
from common.metrics import plot_similarity_distribution
from common.plot_style import setup_cn_font
from common.qwen3_data import (PairDataset, PositivePairDataset, balance_rows,
                               collate_pairs, eval_biencoder, load_jsonl)
from common.qwen3_match import (build_biencoder, build_tokenizer, find_model_dir,
                                load_biencoder_adapter)

DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "outputs" / "checkpoints"
LOG_DIR = ROOT / "outputs" / "logs"
FIG_DIR = ROOT / "outputs" / "figures"


# ── 两个 loss ─────────────────────────────────────────────────────────────

def loss_cosine(emb_a, emb_b, labels, margin):
    """CosineEmbeddingLoss：正例拉近、负例推远到 margin 之外"""
    y = labels.float() * 2 - 1                        # 0/1 → -1/+1
    return F.cosine_embedding_loss(emb_a, emb_b, y, margin=margin)


def loss_triplet_cosine(emb_a, emb_p, emb_n, margin):
    """
    余弦空间的三元组损失：relu(cos(a,n) - cos(a,p) + margin)

    为什么不用 nn.TripletMarginLoss：那个默认是欧氏距离；本项目检索全程用余弦，
    直接在余弦上优化更一致（向量已 L2 归一化，两者单调等价但梯度尺度不同）。
    """
    sim_pos = (emb_a * emb_p).sum(dim=-1)
    sim_neg = (emb_a * emb_n).sum(dim=-1)
    return F.relu(sim_neg - sim_pos + margin).mean()


def in_batch_hard_negatives(emb_a, emb_p):
    """batch 内最难负例：在 emb_p 里找与 emb_a[i] 最相似、且 != i 的那条"""
    sim = emb_a @ emb_p.T
    sim.fill_diagonal_(float("-inf"))
    idx = sim.argmax(dim=1)
    return emb_p[idx]


# ── 训练一个 epoch ────────────────────────────────────────────────────────

def loss_infonce(emb_a, emb_b, temperature=0.05):
    """
    对称 InfoNCE（等价于 sentence-transformers 的 MultipleNegativesRankingLoss）

    为什么加这个 loss（实测结论）：
      CosineEmbeddingLoss / TripletLoss 都靠 margin 设定「多远算不相似」，
      而 Qwen3 的余弦尺度本身就挤在 0.79~0.86（零样本实测），margin=0.3 相当于
      要求把负例压到 0.3 以下 —— 会把预训练表示空间整体压扁，训练后 AUC 反而下降。
      InfoNCE 不做绝对尺度要求，只要求「正例比 batch 内其他样本更近」，
      天然适配这种「所有相似度都偏高」的表示，也不需要 label。

    batch 内除对角线外全当负例，所以 batch 越大越强（本项目受 8 GB 限制用 16）。
    """
    logits = (emb_a @ emb_b.T) / temperature
    target = torch.arange(logits.size(0), device=logits.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def train_epoch(model, loader, optimizer, scheduler, device, epoch, args, logger,
                mode):
    model.train()
    total_loss, total_n, step = 0.0, 0, 0
    optimizer.zero_grad(set_to_none=True)

    for batch in loader:
        a = {"input_ids": batch["input_ids_a"].to(device, non_blocking=True),
             "attention_mask": batch["attention_mask_a"].to(device, non_blocking=True)}
        b = {"input_ids": batch["input_ids_b"].to(device, non_blocking=True),
             "attention_mask": batch["attention_mask_b"].to(device, non_blocking=True)}
        labels = batch["label"].to(device, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb_a, emb_b = model(a, b)
            if mode == "triplet":
                # 正例对里两个方向都当 anchor，负例取 batch 内最难
                emb_n = in_batch_hard_negatives(emb_a, emb_b)
                loss = (loss_triplet_cosine(emb_a, emb_b, emb_n, args.margin)
                        + loss_triplet_cosine(emb_b, emb_a,
                                              in_batch_hard_negatives(emb_b, emb_a),
                                              args.margin)) / 2
            elif mode == "infonce":
                loss = loss_infonce(emb_a, emb_b, args.temperature)
            else:
                loss = loss_cosine(emb_a, emb_b, labels, args.margin)
            loss = loss / args.grad_accum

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

    # 兜底：步数不足 log_every 时也要有曲线数据（否则 steps.jsonl 是空文件）
    if step % args.log_every != 0:
        logger.log_step(epoch=epoch, step=step, loss=loss.item() * args.grad_accum,
                        lr=scheduler.get_last_lr()[0])

    return total_loss / max(total_n, 1)


# ── 主流程 ────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    setup_cn_font()                    # 图上中文不显示方块
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    suffix = f"_{args.tag}" if args.tag else ""
    method = f"biencoder_{args.loss}_qwen3{suffix}"
    logger = TrainLogger(method=method, args=args, root=ROOT, log_every=args.log_every)
    reset_gpu_peak()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = find_model_dir(extra_roots=[args.model_dir] if args.model_dir else None)
    tok = build_tokenizer(model_dir)

    print(f"设备 {device}  基座 {model_dir.name}")
    print(f"loss={args.loss}  epochs={args.epochs}  bs={args.batch_size}  "
          f"len={args.max_length}  lr={args.lr}  lora_r={args.lora_r}")

    train_rows = load_jsonl(DATA_DIR / args.train_file)
    if args.balance_train:
        train_rows = balance_rows(train_rows, args.balance_train, seed=args.seed)
    val_rows = load_jsonl(DATA_DIR / args.val_file)
    print(f"训练 {len(train_rows)} 对 / 验证 {len(val_rows)} 对")

    DS = PositivePairDataset if args.loss in ("triplet", "infonce") else PairDataset
    train_ds = DS(rows=train_rows, tokenizer=tok, max_length=args.max_length)
    val_ds = PairDataset(rows=val_rows, tokenizer=tok, max_length=args.max_length)
    # 固定长度 padding + 关 pin_memory：
    #   动态长度配合 pin_memory 会让锁页内存分配器缓存无数尺寸的块，
    #   进程私有内存涨到 9.5 GB 被换页，训练越跑越慢（实测 0.59 → 2.5 s/步）。
    collate = lambda b: collate_pairs(b, tok.pad_token_id, args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=False,
                              collate_fn=collate, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                            num_workers=args.num_workers, pin_memory=False,
                            collate_fn=collate)

    model = (load_biencoder_adapter(model_dir, args.init_adapter).to(device)
             if args.init_adapter else
             build_biencoder(model_dir, use_lora=True, r=args.lora_r,
                             alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                             gradient_checkpointing=bool(args.grad_ckpt)).to(device))
    if args.init_adapter:
        print(f"从已有 adapter 继续训：{args.init_adapter}")
    logger.params = count_params(model)
    print(f"可训练参数: {logger.params}")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs // args.grad_accum
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps)
    print(f"总步数 {total_steps}")

    adapter_dir = CKPT_DIR / f"{method}_lora"
    best_f1, best_epoch, best_thr = -1.0, 0, 0.5

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device,
                                 epoch, args, logger, mode=args.loss)
        vm = eval_biencoder(model, val_loader, device, find_threshold=True)
        elapsed = time.time() - t0

        print(f"Epoch {epoch}/{args.epochs} | loss={train_loss:.4f} | "
              f"acc={vm['accuracy']:.4f} f1w={vm['f1']:.4f} f1pos={vm['f1_pos']:.4f} "
              f"auc={vm['auc']:.4f} thr={vm['threshold']:.2f} | {elapsed:.0f}s")
        torch.cuda.empty_cache()          # 每 epoch 归还缓存，避免碎片累积
        logger.log_epoch(epoch=epoch, train_loss=train_loss, epoch_time_s=elapsed,
                         val_acc=vm["accuracy"], val_f1_weighted=vm["f1"],
                         val_f1_pos=vm["f1_pos"],
                         extra={"threshold": round(vm["threshold"], 4),
                                "auc": round(vm["auc"], 4),
                                "lr": scheduler.get_last_lr()[0]})

        if vm["f1"] > best_f1:
            best_f1, best_epoch, best_thr = vm["f1"], epoch, vm["threshold"]
            model.backbone.save_pretrained(str(adapter_dir))
            print(f"  ✓ 最优 adapter 已保存 → {adapter_dir}")

    # ── 用最优 adapter 重新评估 + 画分布图 ────────────────────────────────
    print("\n加载最优 adapter 复评…")
    model = load_biencoder_adapter(model_dir, adapter_dir).to(device)
    vm = eval_biencoder(model, val_loader, device, find_threshold=False,
                        threshold=best_thr)
    print(f"最优 epoch={best_epoch} thr={best_thr:.2f} | acc={vm['accuracy']:.4f} "
          f"f1w={vm['f1']:.4f} f1pos={vm['f1_pos']:.4f} auc={vm['auc']:.4f}")

    plot_similarity_distribution(
        vm["similarities"], vm["labels"], best_thr,
        FIG_DIR / f"{method}_sim_dist.png",
        title=f"{method} 相似度分布 (thr={best_thr:.2f})")

    logger.finalize(
        train_elapsed_s=round(sum(r["epoch_time_s"] for r in logger.epochs), 1),
        best_epoch=best_epoch, best_val_f1=round(best_f1, 4),
        threshold=round(float(best_thr), 4), adapter=str(adapter_dir),
        peak_gpu_mb=peak_gpu_mb(),
    )
    print(f"\n完成。日志 → {LOG_DIR}")
    return 0


def parse_args():
    p = argparse.ArgumentParser(description="BiEncoder 训练（Qwen3 + LoRA）")
    p.add_argument("--loss", default="cosine", choices=["cosine", "triplet", "infonce"])
    p.add_argument("--temperature", type=float, default=0.05,
                   help="InfoNCE 温度（越小越锐利）")
    p.add_argument("--model_dir", default="")
    p.add_argument("--init_adapter", default="",
                   help="从已有 LoRA adapter 继续训（域迁移 S2/S3 用）")
    p.add_argument("--train_file", default="afqmc/train.jsonl")
    p.add_argument("--val_file", default="afqmc/validation.jsonl")
    p.add_argument("--max_length", type=int, default=64)
    # 实测：8 GB 卡上 bs=32 会吃到 7938 MiB（贴 8 GB 上限 → Windows 显存换页，
    # 单步从 0.57 s 掉到 5.7 s，慢 10 倍）。bs=16 + grad_accum=2 等效 batch 32 且快得多。
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--balance_train", type=int, default=0)
    p.add_argument("--grad_ckpt", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--tag", default="")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(main())
