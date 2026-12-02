# -*- coding: utf-8 -*-
"""
两阶段级联评测（实验 E6）：BiEncoder 召回 Top-K → CrossEncoder 精排

为什么单独写这个脚本：
  成对二分类（"这两句像不像"）和级联检索（"从库里找最像的那条"）是两种任务。
  E2/E3 的 F1 只说明「打分能力」，E6 要回答的是生产问题：
    **多花 K 倍算力做精排，能把 Top-1 命中率抬多少？K 取多少才划算？**

做法：
  库   = 验证集里 sentence2 去重后的集合（约几千条，模拟真实 FAQ/文档库）
  query = 验证集的 sentence1，正解 = 它配对的那条 sentence2
  1) 双塔编码 query 和库 → 余弦 → 取 Top-K 候选
  2) 对候选逐对跑 CrossEncoder → 取概率最高的作 Top-1
  3) 分别报「双塔 Top-1」与「级联 Top-1」的命中率差

用法：
  python eval/eval_cascade.py --ks 10 20 50
  python eval/eval_cascade.py --data_file bq_corpus/test.jsonl --ks 10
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

DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "outputs" / "checkpoints"


def main():
    args = parse_args()
    reset_gpu_peak()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = find_model_dir()
    tok = build_tokenizer(model_dir)

    rows = load_jsonl(DATA_DIR / args.data_file)
    if args.limit:
        rows = rows[:args.limit]

    # ── 建「库」：sentence2 去重 ─────────────────────────────────────────
    lib_texts, lib_index = [], {}
    for r in rows:
        s2 = r["sentence2"]
        if s2 not in lib_index:
            lib_index[s2] = len(lib_texts)
            lib_texts.append(s2)
    gold = np.array([lib_index[r["sentence2"]] for r in rows])
    queries = [r["sentence1"] for r in rows]
    print(f"库 {len(lib_texts)} 条（sentence2 去重）  query {len(queries)} 条")

    bi = load_biencoder_adapter(model_dir, CKPT_DIR / f"{args.bi_adapter}").to(device)
    ce = load_crossencoder_adapter(model_dir, CKPT_DIR / f"{args.ce_adapter}").to(device)

    t0 = time.time()
    qv = encode_texts(bi, tok, queries, device, max_length=64, batch_size=64).numpy()
    lv = encode_texts(bi, tok, lib_texts, device, max_length=64, batch_size=64).numpy()
    t_enc = time.time() - t0
    scores = qv @ lv.T                                    # [Nq, Nlib]
    print(f"双塔编码 {len(queries) + len(lib_texts)} 句  {t_enc:.1f}s")

    order = np.argsort(-scores, axis=1)
    bi_top1 = float((order[:, 0] == gold).mean())
    print(f"双塔 Top-1 命中率: {bi_top1:.4f}")

    results = {"lib_size": len(lib_texts), "n_query": len(queries),
               "bi_top1": round(bi_top1, 4), "cascade": {}}

    for K in args.ks:
        K = min(K, len(lib_texts))
        cand = order[:, :K]
        pairs, meta = [], []
        for qi in range(len(queries)):
            for rank, li in enumerate(cand[qi]):
                pairs.append((queries[qi], lib_texts[li]))
                meta.append((qi, li, rank))

        ds = CrossDataset(rows=[{"sentence1": a, "sentence2": b, "label": 0}
                                for a, b in pairs],
                          tokenizer=tok, max_length=args.max_length, sep="\n")
        dl = DataLoader(ds, batch_size=args.ce_batch, shuffle=False,
                        collate_fn=lambda b: collate_cross(b, tok.pad_token_id,
                                                           args.max_length))
        probs, t0 = [], time.time()
        with torch.no_grad():
            for batch in dl:
                out = ce(batch["input_ids"].to(device),
                         batch["attention_mask"].to(device)).float().cpu()
                probs.append(torch.softmax(out, dim=-1)[:, 1].numpy())
        probs = np.concatenate(probs)
        t_ce = time.time() - t0

        # 每个 query 在 K 个候选里挑 CE 概率最高的
        ce_top1 = np.zeros(len(queries), dtype=int)
        for qi in range(len(queries)):
            seg = probs[qi * K:(qi + 1) * K]
            ce_top1[qi] = cand[qi][int(seg.argmax())]
        acc = float((ce_top1 == gold).mean())

        # 双塔 Top-K 召回率：级联的理论上界
        recall_k = float((cand == gold[:, None]).any(axis=1).mean())
        results["cascade"][str(K)] = {
            "recall_at_k": round(recall_k, 4),
            "ce_top1": round(acc, 4),
            "ce_calls_per_query": K,
            "ce_time_s": round(t_ce, 1),
            "ms_ce_per_query": round(t_ce / len(queries) * 1000, 2),
        }
        print(f"K={K:>3}  双塔 R@{K}={recall_k:.4f}  级联 Top-1={acc:.4f}  "
              f"（双塔 {bi_top1:.4f} → +{acc - bi_top1:+.4f}）  "
              f"CE {t_ce/len(queries)*1000:.1f} ms/query")

    results["peak_gpu_mb"] = round(peak_gpu_mb(), 1)
    method = f"cascade_{Path(args.data_file).stem}"
    with EvalLogger(method=method, args=args, root=ROOT) as lg:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        lg.finalize(metrics=results)
    return 0


def parse_args():
    p = argparse.ArgumentParser(description="两阶段级联评测")
    p.add_argument("--data_file", default="afqmc/validation.jsonl")
    p.add_argument("--bi_adapter", default="biencoder_infonce_qwen3_lora")
    p.add_argument("--ce_adapter", default="crossencoder_qwen3_lora")
    p.add_argument("--ks", type=int, nargs="+", default=[10, 20, 50])
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--ce_batch", type=int, default=64)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(main())
