# -*- coding: utf-8 -*-
"""
诊断：CrossEncoder 级联为什么反而更差？

E6 与 E7 都出现同一个反常现象：
  双塔召回 Top-1 = 0.725（金融 FAQ），叠加 CrossEncoder 精排后掉到 0.622。
级联理论上只会更好（候选集不变，只是重排），除非 **CE 把正确答案排到了后面**。

这个脚本直接验证：
  1. gold 在「双塔 Top-K」里排第几？
  2. 同一个 gold 在「CE 重排后」排第几？
  3. CE 给 gold 的分数 vs 给其他候选的分数，差多少？

如果 CE 的排名系统性变差，且分数差很小 → 说明 CE 学的是「句式相似」而不是「语义等价」，
在「候选彼此都很像」的集合上就失去分辨力。

用法：python code/faq/diagnose_cascade.py --n 200 --topk 10
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from common.qwen3_data import CrossDataset, collate_cross, encode_texts, load_jsonl
from common.qwen3_match import (build_tokenizer, find_model_dir,
                                load_biencoder_adapter,
                                load_crossencoder_adapter)

DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "outputs" / "checkpoints"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_file", default="afqmc/validation.jsonl")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--max_length", type=int, default=128)
    args = ap.parse_args()

    device = torch.device("cuda")
    md = find_model_dir()
    tok = build_tokenizer(md)
    rows = load_jsonl(DATA_DIR / args.data_file)[:args.n]

    lib_texts, lib_index = [], {}
    for r in rows:
        if r["sentence2"] not in lib_index:
            lib_index[r["sentence2"]] = len(lib_texts)
            lib_texts.append(r["sentence2"])
    gold = np.array([lib_index[r["sentence2"]] for r in rows])
    queries = [r["sentence1"] for r in rows]
    print(f"query {len(queries)}  库 {len(lib_texts)}")

    bi = load_biencoder_adapter(md, CKPT_DIR / "biencoder_triplet_qwen3_lora").to(device)
    ce = load_crossencoder_adapter(md, CKPT_DIR / "crossencoder_qwen3_lora").to(device)

    qv = encode_texts(bi, tok, queries, device).numpy()
    lv = encode_texts(bi, tok, lib_texts, device).numpy()
    scores = qv @ lv.T
    cand = np.argsort(-scores, axis=1)[:, :args.topk]

    hit_in_cand = (cand == gold[:, None]).any(axis=1)
    print(f"gold 落在双塔 Top{args.topk} 内: {hit_in_cand.mean():.4f}")

    bi_rank = np.full(len(queries), -1)
    for i in range(len(queries)):
        w = np.where(cand[i] == gold[i])[0]
        if len(w):
            bi_rank[i] = w[0]

    # CE 精排
    pairs = [(queries[i], lib_texts[c]) for i in range(len(queries)) for c in cand[i]]
    ds = CrossDataset(rows=[{"sentence1": a, "sentence2": b, "label": 0} for a, b in pairs],
                      tokenizer=tok, max_length=args.max_length, sep="\n")
    dl = DataLoader(ds, batch_size=64, shuffle=False,
                    collate_fn=lambda b: collate_cross(b, tok.pad_token_id, args.max_length))
    probs, t0 = [], __import__("time").time()
    with torch.no_grad():
        for batch in dl:
            out = ce(batch["input_ids"].to(device), batch["attention_mask"].to(device)).float().cpu()
            probs.append(torch.softmax(out, dim=-1)[:, 1].numpy())
    probs = np.concatenate(probs).reshape(len(queries), args.topk)

    ce_rank = np.full(len(queries), -1)
    ce_top1 = np.zeros(len(queries), dtype=int)
    for i in range(len(queries)):
        order = np.argsort(-probs[i])
        ce_top1[i] = cand[i][order[0]]
        w = np.where(order == bi_rank[i])[0]
        if len(w):
            ce_rank[i] = w[0]

    bi_top1 = float((cand[:, 0] == gold).mean())
    ce_top1_acc = float((ce_top1 == gold).mean())

    # 只在「gold 在候选内」的子集上比排名（这才是 CE 该起作用的地方）
    m = hit_in_cand
    print(f"\n=== 只在 gold 命中候选的 {m.sum()} 条上比较 ===")
    print(f"双塔 Top-1 命中率: {bi_top1:.4f}")
    print(f"级联 Top-1 命中率: {ce_top1_acc:.4f}")
    print(f"gold 的平均双塔排名(0起): {bi_rank[m].mean():.2f}")
    print(f"gold 的平均 CE 排名(0起): {ce_rank[m].mean():.2f}  "
          f"（变大=CE 把正确答案往后推）")
    better = (ce_rank[m] < bi_rank[m]).mean()
    worse = (ce_rank[m] > bi_rank[m]).mean()
    same = 1 - better - worse
    print(f"CE 让排名变好 {better:.1%} / 不变 {same:.1%} / 变差 {worse:.1%}")

    # CE 的分数区分度：gold 分数 vs 同组最高分
    gs = probs[np.arange(len(queries)), np.clip(bi_rank, 0, None)]
    mx = probs.max(axis=1)
    gap = (mx - gs)[m]
    print(f"\nCE 分数: gold 均分 {gs[m].mean():.4f}  同组最高均分 {mx[m].mean():.4f}  "
          f"平均差 {gap.mean():.4f}")
    print(f"CE 分数标准差(组内平均): {probs.std(axis=1).mean():.4f}")
    print("→ 差值如果很小、组内标准差也很小，说明 CE 对「彼此都像」的候选几乎没有分辨力")
    return 0


if __name__ == "__main__":
    sys.exit(main())
