# -*- coding: utf-8 -*-
"""
混合两个句对数据集（S3 混合微调用）

为什么要去重：LCQMC 与 BQ 都是公开数据集，本身不重叠，但混进来后再跑一次
「同一条句对出现在 train 和 val」会悄悄抬高指标。所以这里按 (s1,s2) 去重，
并顺带检查组间重叠。

用法：
  python code/tools/mix_data.py `
    --inputs code/data/lcqmc/train_sample_30k.jsonl code/data/bq_corpus/train_sample_10k.jsonl `
    --out code/data/mix/lcqmc_bq_mix.jsonl
"""
import argparse
import json
import random
import sys
from pathlib import Path


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seen, merged, stats = set(), [], []
    for p in args.inputs:
        rows = load(p)
        added = 0
        for r in rows:
            key = (r["sentence1"].strip(), r["sentence2"].strip())
            if key in seen:
                continue
            seen.add(key)
            merged.append({"sentence1": r["sentence1"], "sentence2": r["sentence2"],
                           "label": int(r["label"])})
            added += 1
        stats.append((Path(p).name, len(rows), added))

    random.Random(args.seed).shuffle(merged)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    pos = sum(1 for r in merged if r["label"] == 1)
    for name, n, added in stats:
        print(f"  {name}: 读入 {n}，去重后新增 {added}")
    print(f"混合后 {len(merged)} 条（正例 {pos} / {pos / len(merged):.1%}）→ {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
