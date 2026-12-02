# -*- coding: utf-8 -*-
"""
FAQ 库检索评测（实验 E7）—— 通用库 + 金融库 × 三种方案

任务与成对二分类不同：这里是 **1:N 检索**。
  query 进来 → 在 120 条 FAQ 里找最像的那条 → 判断「库里到底有没有答案」

三种方案：
  bi_cosine  : 双塔(E2) 编码 → 余弦 Top-k（纯向量召回）
  bi_triplet : 双塔(E3) 编码 → 余弦 Top-k（难负例版）
  bi_cross   : 双塔(E2) 召回 Top-K → CrossEncoder(E4) 逐对精排（两阶段级联）

两套指标分开报（混在一起会看不清问题在哪）：
  排序指标  Recall@1/5/10、MRR@10  ← 假定库里一定有答案，衡量"排得准不准"
  应答指标  阈值、误命中率、应答 P/R/F1 ← 衡量"该不该答"，用库外 query 标定

用法：
  python faq/eval_faq.py --domain general --method bi_cosine
  python faq/eval_faq.py --domain finance --method bi_cross --topk 10
  python faq/eval_faq.py --domain general --method bi_cosine --reuse_index
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from common.log_utils import EvalLogger, peak_gpu_mb, reset_gpu_peak
from common.qwen3_data import (CrossDataset, collate_cross, encode_texts, load_jsonl)
from common.qwen3_match import (build_tokenizer, find_model_dir,
                                load_biencoder_adapter,
                                load_crossencoder_adapter)

FAQ_DIR = ROOT / "data" / "faq"
IDX_DIR = ROOT / "outputs" / "faq_index"
CKPT_DIR = ROOT / "outputs" / "checkpoints"


# ── 建库 ──────────────────────────────────────────────────────────────────

def build_or_load_index(model, tok, items, domain, device, reuse=False, tag=""):
    IDX_DIR.mkdir(parents=True, exist_ok=True)
    path = IDX_DIR / f"faq_index_{domain}_{tag or 'enc'}.npz"
    if reuse and path.exists():
        z = np.load(path, allow_pickle=True)
        print(f"复用索引 {path.name}  shape={z['vecs'].shape}")
        return z["faq_ids"], z["vecs"]

    t0 = time.time()
    texts = [it["question"] for it in items]
    vecs = encode_texts(model, tok, texts, device, max_length=64, batch_size=64)
    vecs = vecs.numpy().astype(np.float32)
    ids = np.array([it["faq_id"] for it in items])
    np.savez(path, faq_ids=ids, vecs=vecs)
    print(f"建库完成 {len(items)} 条  shape={vecs.shape}  用时 {time.time() - t0:.1f}s")
    return ids, vecs


# ── 排序指标 ──────────────────────────────────────────────────────────────

def ranking_metrics(scores, gold_idx, ks=(1, 5, 10)):
    """只统计「有正解」的 query"""
    valid = np.where(gold_idx >= 0)[0]
    s = scores[valid]
    g = gold_idx[valid]
    order = np.argsort(-s, axis=1)                       # [N, Nlib]

    out = {}
    for k in ks:
        hit = (order[:, :k] == g[:, None]).any(axis=1)
        out[f"recall@{k}"] = round(float(hit.mean()), 4)
    # MRR@10
    rank = np.array([np.where(order[i, :10] == g[i])[0] for i in range(len(g))],
                    dtype=object)
    rr = []
    for i, r in enumerate(rank):
        rr.append(1.0 / (r[0] + 1) if len(r) else 0.0)
    out["mrr@10"] = round(float(np.mean(rr)), 4)
    out["top1_acc"] = round(float((order[:, 0] == g).mean()), 4)
    out["n"] = int(len(g))
    return out


def answer_metrics(scores, gold_idx, n_lib):
    """
    应答口径：阈值判断「库里有没有答案」
      正样本分数 = 有正解 query 的 gold 分数
      负样本分数 = 库外 query 的 Top-1 分数
    两者拼起来搜阈值 —— 这才是阈值真正的用途。
    """
    from common.threshold import find_best_threshold

    valid = np.where(gold_idx >= 0)[0]
    null = np.where(gold_idx < 0)[0]
    gold_score = scores[valid, gold_idx[valid]]
    null_top1 = scores[null].max(axis=1) if len(null) else np.array([])

    thr = find_best_threshold(np.concatenate([gold_score, null_top1]),
                              np.concatenate([np.ones(len(valid)), np.zeros(len(null))]))
    # 误命中率：库外 query 里 Top-1 分数 >= 阈值的比例（越高越危险）
    false_hit = float((null_top1 >= thr).mean()) if len(null) else float("nan")
    # 应答率：有正解 query 里 gold 分数过阈值的比例
    hit_rate = float((gold_score >= thr).mean())
    return {
        "threshold": round(float(thr), 4),
        "gold_score_passed": round(hit_rate, 4),
        "false_hit_rate": round(float(false_hit), 4),
        "null_n": int(len(null)),
    }


# ── 主流程 ────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    reset_gpu_peak()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = find_model_dir()
    tok = build_tokenizer(model_dir)

    data = json.load(open(FAQ_DIR / f"faq_{args.domain}.json", encoding="utf-8"))
    items = data["items"]
    queries = load_jsonl(FAQ_DIR / f"query_{args.domain}.jsonl")
    id2idx = {it["faq_id"]: i for i, it in enumerate(items)}
    gold_idx = np.array([id2idx.get(q["gold_faq_id"], -1) if q.get("gold_faq_id") else -1
                         for q in queries])
    print(f"[{args.domain}] 库 {len(items)} 条  query {len(queries)} 条"
          f"（有正解 {(gold_idx >= 0).sum()} / 库外 {(gold_idx < 0).sum()}）")

    method = f"faq_{args.domain}_{args.method}"
    with EvalLogger(method=method, args=args, root=ROOT) as lg:
        # 1) 双塔：编码库 + 编码 query
        if args.method in ("bi_cosine", "bi_triplet", "bi_infonce", "bi_cross"):
            enc_map = {
                "bi_cosine":  "biencoder_cosine_qwen3_lora",
                "bi_triplet": "biencoder_triplet_qwen3_lora",
                "bi_infonce": "biencoder_infonce_qwen3_lora",
                "bi_cross":   "biencoder_infonce_qwen3_lora",
            }
            adapter = CKPT_DIR / enc_map[args.method]
            if not adapter.exists():
                raise FileNotFoundError(f"找不到 adapter: {adapter}（先跑对应训练）")
            enc = load_biencoder_adapter(model_dir, adapter).to(device)
            print(f"encoder = {adapter.name}")
            ids, lib_vecs = build_or_load_index(enc, tok, items, args.domain, device,
                                                reuse=bool(args.reuse_index),
                                                tag=args.method)

            t0 = time.time()
            q_vecs = encode_texts(enc, tok, [q["query"] for q in queries], device,
                                  max_length=64, batch_size=64).numpy()
            t_enc = (time.time() - t0) / max(len(queries), 1) * 1000

            t0 = time.time()
            scores = q_vecs @ lib_vecs.T                     # [Nq, Nlib]
            t_ret = (time.time() - t0) / max(len(queries), 1) * 1000

        # 2) 级联：双塔召回 Top-K → CrossEncoder 精排
        if args.method == "bi_cross":
            ce_adapter = CKPT_DIR / "crossencoder_qwen3_lora"
            if not ce_adapter.exists():
                raise FileNotFoundError(f"找不到 CrossEncoder: {ce_adapter}")
            ce = load_crossencoder_adapter(model_dir, ce_adapter).to(device)

            topk = min(args.topk, len(items))
            cand = np.argsort(-scores, axis=1)[:, :topk]
            pairs = []
            for qi, row in enumerate(cand):
                for li in row:
                    pairs.append((queries[qi]["query"], items[li]["question"]))
            print(f"精排 {len(pairs)} 对（{len(queries)} query × top{topk}）")

            ds = CrossDataset(rows=[{"sentence1": a, "sentence2": b, "label": 0}
                                    for a, b in pairs],
                              tokenizer=tok, max_length=args.max_length, sep="\n")
            dl = DataLoader(ds, batch_size=args.ce_batch, shuffle=False,
                            collate_fn=lambda b: collate_cross(b, tok.pad_token_id,
                                                               args.max_length))
            plogits, t0 = [], time.time()
            with torch.no_grad():
                for batch in dl:
                    out = ce(batch["input_ids"].to(device),
                             batch["attention_mask"].to(device)).float().cpu()
                    plogits.append(torch.softmax(out, dim=-1)[:, 1].numpy())
            probs = np.concatenate(plogits).reshape(len(queries), topk)
            t_ce = (time.time() - t0) / max(len(queries), 1) * 1000

            # 精排后重排分数：候选内用 CE 概率，库外位置填 -inf
            rerank = np.full_like(scores, -1e9, dtype=np.float32)
            for qi, row in enumerate(cand):
                rerank[qi, row] = probs[qi]
            scores = rerank
            t_ret = t_ret + t_ce
            print(f"CrossEncoder 精排用时 {t_ce:.1f} ms/query")

        rank = ranking_metrics(scores, gold_idx)
        ans = answer_metrics(scores, gold_idx, len(items))
        metrics = {**rank, **ans,
                   "ms_encode_per_query": round(t_enc, 3),
                   "ms_search_per_query": round(t_ret, 3),
                   "lib_size": len(items),
                   "peak_gpu_mb": round(peak_gpu_mb(), 1)}
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        lg.finalize(metrics=metrics)

    return 0


def parse_args():
    p = argparse.ArgumentParser(description="FAQ 检索评测")
    p.add_argument("--domain", default="general", choices=["general", "finance"])
    p.add_argument("--method", default="bi_infonce",
                   choices=["bi_cosine", "bi_triplet", "bi_infonce", "bi_cross"])
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--ce_batch", type=int, default=64)
    p.add_argument("--reuse_index", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(main())
