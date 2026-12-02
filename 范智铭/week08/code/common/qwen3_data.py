# -*- coding: utf-8 -*-
"""
Qwen3 版数据集与评估（无 token_type_ids）

与课程 `common/data.py` 的差别：
  1. 不产出 token_type_ids（Qwen3 不接受）
  2. 不在 Dataset 里 pad 到固定长度，而是在 collate 里 pad 到「本 batch 最长」
     —— 短句多的 batch 省显存、也更快（8 GB 卡上这点很关键）
  3. Triplet 不再预先随机配负例，只提供正例对；难负例在训练循环里用 **batch 内挖掘**
     （与 anchor 最相似、但不是它自己 positive 的那条），这是本项目 E3 的设定

评估直接复用 `common/metrics.py` 的 binary_metrics / plot_similarity_distribution，
以及 `common/threshold.py` 的 find_best_threshold —— 口径与课程基线完全一致。
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from common.qwen3_match import pad_left


# ── 基础 ──────────────────────────────────────────────────────────────────

def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def balance_rows(rows, n_each, seed=42):
    """正负各取 n_each 条（不均衡训练集用）"""
    pos = [r for r in rows if int(r["label"]) == 1]
    neg = [r for r in rows if int(r["label"]) == 0]
    rng = random.Random(seed)
    picked = rng.sample(pos, min(n_each, len(pos))) + rng.sample(neg, min(n_each, len(neg)))
    rng.shuffle(picked)
    return picked


def _tok(tok, text, max_length):
    return tok(text, truncation=True, max_length=max_length)["input_ids"]


# ── 句对（Cosine / 评估通用） ─────────────────────────────────────────────

class PairDataset(Dataset):
    """每样本：(ids_a, ids_b, label)，未 pad"""

    def __init__(self, data_path=None, tokenizer=None, max_length=64, rows=None):
        self.rows = rows if rows is not None else load_jsonl(data_path)
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        return {
            "a_ids": _tok(self.tok, r["sentence1"], self.max_length),
            "b_ids": _tok(self.tok, r["sentence2"], self.max_length),
            "label": int(r["label"]),
        }


def collate_pairs(batch, pad_id, target_len=None):
    ids_a, mask_a = pad_left([b["a_ids"] for b in batch], pad_id, target_len)
    ids_b, mask_b = pad_left([b["b_ids"] for b in batch], pad_id, target_len)
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    return {
        "input_ids_a": ids_a, "attention_mask_a": mask_a,
        "input_ids_b": ids_b, "attention_mask_b": mask_b,
        "label": labels,
    }


# ── 正例对（Triplet 专用：负例在 batch 内挖） ──────────────────────────────

class PositivePairDataset(Dataset):
    """只保留 label=1 的句对，供 batch 内难负例挖掘使用"""

    def __init__(self, data_path=None, tokenizer=None, max_length=64, rows=None):
        rows = rows if rows is not None else load_jsonl(data_path)
        self.rows = [r for r in rows if int(r["label"]) == 1]
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        return {
            "a_ids": _tok(self.tok, r["sentence1"], self.max_length),
            "b_ids": _tok(self.tok, r["sentence2"], self.max_length),
            "label": 1,
        }


# ── 拼接句对（CrossEncoder 专用） ─────────────────────────────────────────

class CrossDataset(Dataset):
    """
    两句拼成一个序列：s1 + "\\n" + s2

    为什么用换行而不是 [SEP]：Qwen3 是 decoder-only，没有 segment embedding，
    换行在预训练语料里大量出现，是最自然的分隔符。
    """

    def __init__(self, data_path=None, tokenizer=None, max_length=128, rows=None,
                 sep="\n"):
        self.rows = rows if rows is not None else load_jsonl(data_path)
        self.tok = tokenizer
        self.max_length = max_length
        self.sep = sep

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        text = f"{r['sentence1']}{self.sep}{r['sentence2']}"
        return {
            "ids": _tok(self.tok, text, self.max_length),
            "label": int(r["label"]),
        }


def collate_cross(batch, pad_id, target_len=None):
    ids, mask = pad_left([b["ids"] for b in batch], pad_id, target_len)
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    return {"input_ids": ids, "attention_mask": mask, "label": labels}


# ── 难负例挖掘（batch 内） ────────────────────────────────────────────────

def in_batch_hard_negatives(emb_a, emb_b):
    """
    返回 (neg_ids, neg_mask_valid)。

    做法：anchor = emb_a[i]，positive = emb_b[i]。
    在整个 batch 的 emb_b 里找与 emb_a[i] 最相似、且下标 != i 的那一条作为难负例。
    （batch 内通常都是同域句子，所以「最相似的非配对项」天然就是难负例）

    返回的 neg_index[i] 是 emb_b 里的行号。
    """
    sim = emb_a @ emb_b.T                                   # [B, B]
    sim.fill_diagonal_(float("-inf"))                        # 排除自身 positive
    neg_idx = sim.argmax(dim=1)                              # [B]
    return neg_idx, sim.max(dim=1).values


# ── 评估（口径与课程一致，只是不传 token_type_ids） ────────────────────────

@torch.no_grad()
def eval_biencoder(model, loader, device, find_threshold=True, threshold=0.5):
    from common.metrics import binary_metrics
    from common.threshold import find_best_threshold
    from sklearn.metrics import roc_auc_score

    model.eval()
    sims, labels = [], []
    for batch in loader:
        a = {"input_ids": batch["input_ids_a"].to(device),
             "attention_mask": batch["attention_mask_a"].to(device)}
        b = {"input_ids": batch["input_ids_b"].to(device),
             "attention_mask": batch["attention_mask_b"].to(device)}
        ea, eb = model(a, b)
        sims.extend(F.cosine_similarity(ea, eb, dim=-1).float().cpu().tolist())
        labels.extend(batch["label"].tolist())

    sims = np.array(sims)
    labels = np.array(labels)
    if find_threshold:
        threshold = find_best_threshold(sims, labels)
    preds = (sims >= threshold).astype(int)
    res = binary_metrics(labels, preds)
    try:
        res["auc"] = float(roc_auc_score(labels, sims))
    except ValueError:
        res["auc"] = float("nan")
    res.update({"similarities": sims.tolist(), "labels": labels.tolist(),
                "threshold": float(threshold)})
    return res


@torch.no_grad()
def eval_crossencoder(model, loader, device):
    from common.metrics import binary_metrics

    model.eval()
    logits, labels = [], []
    for batch in loader:
        out = model(batch["input_ids"].to(device),
                    batch["attention_mask"].to(device)).float().cpu()
        logits.extend(out.tolist())
        labels.extend(batch["label"].tolist())
    preds = np.argmax(logits, axis=1)
    res = binary_metrics(labels, preds)
    res.update({"logits": logits, "labels": labels})
    return res


# ── 编码工具（FAQ 库 / 检索用） ───────────────────────────────────────────

@torch.no_grad()
def encode_texts(model, tokenizer, texts, device, max_length=64, batch_size=64):
    """批量编码成 L2 归一化向量；左 padding + position_ids 已在 model.encode 内处理"""
    model.eval()
    pad_id = tokenizer.pad_token_id
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        seqs = [_tok(tokenizer, t, max_length) for t in chunk]
        ids, mask = pad_left(seqs, pad_id)
        vec = model.encode(ids.to(device), mask.to(device))
        out.append(vec.float().cpu())
    return torch.cat(out, dim=0) if out else torch.zeros(0, 1024)
