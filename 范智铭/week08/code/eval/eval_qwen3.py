# -*- coding: utf-8 -*-
"""
统一评测脚本（Qwen3）—— 覆盖 E1 零样本 / E2-E3 双塔 / E4 交互型

三种模式共用同一套数据与指标口径（Acc / F1(weighted) / F1(正例) / AUC / 阈值），
保证「零样本 vs 微调」「不同数据」之间的数字可比。

用法：
  # E1 零样本（三种指令前缀消融）
  python eval/eval_qwen3.py --mode zeroshot --prompt_mode none  --tag e1_p0
  python eval/eval_qwen3.py --mode zeroshot --prompt_mode both  --tag e1_p1
  python eval/eval_qwen3.py --mode zeroshot --prompt_mode query --tag e1_p2

  # 训好的双塔（E5a/E5b 的成对判定部分）
  python eval/eval_qwen3.py --mode biencoder --adapter outputs/checkpoints/biencoder_cosine_qwen3_lora --tag e2_eval

  # 训好的交互型
  python eval/eval_qwen3.py --mode crossencoder --adapter outputs/checkpoints/crossencoder_qwen3_lora --tag e4_eval

  # 换数据集（金融 / 通用）
  python eval/eval_qwen3.py --mode biencoder --adapter ... --data_file bq_corpus/test.jsonl --tag e2_on_bq
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from common.log_utils import EvalLogger, peak_gpu_mb, reset_gpu_peak
from common.metrics import binary_metrics
from common.plot_style import setup_cn_font
from common.qwen3_data import (PairDataset, CrossDataset, collate_cross, collate_pairs,
                               eval_biencoder, eval_crossencoder, load_jsonl)
from common.qwen3_match import (build_biencoder, build_crossencoder, build_tokenizer,
                                find_model_dir, load_biencoder_adapter,
                                load_crossencoder_adapter)

DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "outputs" / "figures"

# 官方 query 指令（来自模型自带 config_sentence_transformers.json）
INSTRUCT = ("Instruct: Given a web search query, retrieve relevant passages "
            "that answer the query\nQuery:")


def apply_prompt(rows, mode):
    """指令前缀消融：P0 不加 / P1 双方同加 / P2 只给 query 加"""
    if mode == "none":
        return rows
    if mode == "both":
        return [{**r, "sentence1": INSTRUCT + r["sentence1"],
                 "sentence2": INSTRUCT + r["sentence2"]} for r in rows]
    if mode == "query":
        return [{**r, "sentence1": INSTRUCT + r["sentence1"]} for r in rows]
    raise ValueError(f"未知 prompt_mode: {mode}")


def separation_stats(sims, labels):
    """正/负例相似度的分布统计 —— 比 F1 更能看出「模型有没有区分度」"""
    sims, labels = np.asarray(sims), np.asarray(labels)
    pos, neg = sims[labels == 1], sims[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return {}
    return {
        "sim_pos_mean": round(float(pos.mean()), 4),
        "sim_neg_mean": round(float(neg.mean()), 4),
        "sim_pos_median": round(float(np.median(pos)), 4),
        "sim_neg_median": round(float(np.median(neg)), 4),
        # 中位数差：越大越好。用它选前缀比用 F1 稳（不受阈值搜索抖动影响）
        "separation": round(float(np.median(pos) - np.median(neg)), 4),
    }


def run_biencoder(model_dir, tok, rows, args, device, adapter=None):
    ds = PairDataset(rows=rows, tokenizer=tok, max_length=args.max_length)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    collate_fn=lambda b: collate_pairs(b, tok.pad_token_id,
                                                       args.max_length))

    if adapter:
        model = load_biencoder_adapter(model_dir, adapter).to(device)
    else:
        model = build_biencoder(model_dir, use_lora=False).to(device)

    vm = eval_biencoder(model, dl, device, find_threshold=(args.threshold is None),
                        threshold=(args.threshold if args.threshold is not None else 0.5))
    return model, vm


def run_crossencoder(model_dir, tok, rows, args, device, adapter):
    ds = CrossDataset(rows=rows, tokenizer=tok, max_length=args.max_length,
                      sep=args.sep)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    collate_fn=lambda b: collate_cross(b, tok.pad_token_id,
                                                       args.max_length))
    model = load_crossencoder_adapter(model_dir, adapter).to(device)
    vm = eval_crossencoder(model, dl, device)
    return model, vm


def main():
    args = parse_args()
    setup_cn_font()
    reset_gpu_peak()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = find_model_dir(extra_roots=[args.model_dir] if args.model_dir else None)
    tok = build_tokenizer(model_dir)

    rows = load_jsonl(DATA_DIR / args.data_file)
    if args.limit:
        rows = rows[:args.limit]
    if args.mode == "zeroshot":
        rows = apply_prompt(rows, args.prompt_mode)
    print(f"数据 {args.data_file}  {len(rows)} 对  正例率 "
          f"{np.mean([r['label'] for r in rows]):.3f}")
    print(f"模式 {args.mode}  基座 {model_dir.name}  prompt={args.prompt_mode}")

    tag = f"_{args.tag}" if args.tag else ""
    method = f"{args.mode}_qwen3{tag}"

    with EvalLogger(method=method, args=args, root=ROOT) as lg:
        model, vm = (run_biencoder(model_dir, tok, rows, args, device, args.adapter)
                     if args.mode in ("zeroshot", "biencoder")
                     else run_crossencoder(model_dir, tok, rows, args, device,
                                           args.adapter))

        metrics = {
            "accuracy": round(vm["accuracy"], 4),
            "f1_weighted": round(vm["f1"], 4),
            "f1_pos": round(vm["f1_pos"], 4),
        }
        if "auc" in vm:
            metrics["auc"] = round(vm["auc"], 4)
            metrics["threshold"] = round(float(vm["threshold"]), 4)
            metrics.update(separation_stats(vm["similarities"], vm["labels"]))
        metrics["n"] = len(rows)
        metrics["peak_gpu_mb"] = round(peak_gpu_mb(), 1)

        print(json.dumps(metrics, ensure_ascii=False, indent=2))

        # 相似度分布图（只有 BiEncoder 系有连续分数）
        if "similarities" in vm and args.plot:
            from common.metrics import plot_similarity_distribution
            FIG_DIR.mkdir(parents=True, exist_ok=True)
            plot_similarity_distribution(
                vm["similarities"], vm["labels"], vm["threshold"],
                FIG_DIR / f"{method}_sim_dist.png",
                title=f"{method} 相似度分布")

        lg.finalize(metrics=metrics)
    return 0


def parse_args():
    p = argparse.ArgumentParser(description="统一评测（Qwen3）")
    p.add_argument("--mode", default="zeroshot",
                   choices=["zeroshot", "biencoder", "crossencoder"])
    p.add_argument("--adapter", default="")
    p.add_argument("--model_dir", default="")
    p.add_argument("--data_file", default="afqmc/validation.jsonl")
    p.add_argument("--prompt_mode", default="none", choices=["none", "both", "query"])
    p.add_argument("--max_length", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--sep", default="\n")
    p.add_argument("--threshold", type=float, default=None,
                   help="不给则在本数据上重搜阈值；给了就用固定值（跨集评测用）")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--plot", type=int, default=1)
    p.add_argument("--tag", default="")
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(main())
