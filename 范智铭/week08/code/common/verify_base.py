"""
Qwen3-Embedding-0.6B 基座接入自测（对应项目文档 §3.1 的 T1/T2/T3）

跑通它 = 证明四件事：
  1. 模型能从本地目录加载（不联网）
  2. last-token 池化 + 左 padding 的取值是对的（T1）
  3. L2 归一化生效（T2）
  4. 句向量有语义区分度（T3）

用法：python code/common/verify_base.py
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]          # week08/
MODEL_DIR = ROOT / "pretrain_models" / "Qwen3-Embedding-0.6B"
MAX_LEN = 64


def build():
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), padding_side="left")
    model = AutoModel.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    return tok, model, device


def encode(tok, model, device, texts):
    """左 padding + 修正 position_ids + last-token 池化 + L2 归一化

    为什么必须传 position_ids：
      左 padding 下 token 序列是 [pad, pad, pad, t1, t2, t3]，
      Qwen3 用 RoPE，默认 position_ids = arange(L)，于是真实 token 的位置
      从 3 开始（被 pad 推后了）。同一句单独编码时却从 0 开始 —— 位置不同，
      表示就不同（实测余弦差 0.128）。用 cumsum 把 pad 位置压掉才是对的。
    """
    enc = tok(texts, padding=True, truncation=True, max_length=MAX_LEN,
              return_tensors="pt").to(device)
    mask = enc["attention_mask"].long()
    position_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)        # pad 位置归 0，被 mask 掉无所谓
    with torch.no_grad():
        out = model(input_ids=enc["input_ids"], attention_mask=mask,
                    position_ids=position_ids)
    h = out.last_hidden_state                                   # [B, L, H]
    # 取每行「最后一个 mask=1」的位置：cumsum 在第一个 1 处开始递增，
    # 左 padding 时序列是 [0,0,1,2,..,n]，argmax 落在最后一个真实 token；
    # 右 padding 时会停在 n 不变，argmax 同样落在最后一个真实 token。
    last_idx = mask.cumsum(dim=1).argmax(dim=1)
    vec = h[torch.arange(h.size(0), device=h.device), last_idx]
    return F.normalize(vec.float(), p=2, dim=-1)                # [B, H]


def main():
    print("=" * 60)
    print(f"torch={torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}")
    print(f"model_dir={MODEL_DIR}")

    t0 = time.time()
    tok, model, device = build()
    print(f"load_s={time.time() - t0:.1f}  hidden={model.config.hidden_size}  "
          f"layers={model.config.num_hidden_layers}  dtype={model.dtype}")

    s_alone = "存款有保障吗"
    s_pair_a = "我想问一下转账限额是多少"
    s_pair_b = "手机话费怎么充值"

    # ── T1：同一句单独编码 vs 放在 batch 第 2 位 ────────────────────────────
    v1 = encode(tok, model, device, [s_alone])[0]
    v2 = encode(tok, model, device, [s_pair_a, s_alone, s_pair_b])[1]
    max_diff = (v1 - v2).abs().max().item()
    cos_consist = F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()
    # 判定用余弦一致性：bf16 逐元素有 ~2e-3 的固有抖动，但对齐后余弦应≈1
    t1 = cos_consist > 0.999
    print(f"\n[T1] 同句单编 vs batch 内编  max_diff={max_diff:.6f}  "
          f"cos={cos_consist:.6f}  -> {'PASS' if t1 else 'FAIL'}")

    # ── T2：L2 范数 ────────────────────────────────────────────────────────
    norms = v1.norm().item()
    t2 = abs(norms - 1.0) < 1e-4
    print(f"[T2] L2 范数={norms:.6f}  -> {'PASS' if t2 else 'FAIL'}")

    # ── T3：语义区分度（同义 vs 无关）──────────────────────────────────────
    pairs = [
        ("存款有保障吗", "把钱存在银行安全吗", "positive"),
        ("我把身份证后四位输错了", "身份证号码填错了怎么办", "positive"),
        ("我想要理财产品推荐", "附近哪家火锅店好吃", "negative"),
    ]
    print("[T3] 语义相似度：")
    t3 = True
    for a, b, kind in pairs:
        va = encode(tok, model, device, [a])[0]
        vb = encode(tok, model, device, [b])[0]
        sim = F.cosine_similarity(va.unsqueeze(0), vb.unsqueeze(0)).item()
        if kind == "positive" and sim < 0.6:
            t3 = False
        if kind == "negative" and sim > 0.6:
            t3 = False
        print(f"     {sim:+.4f}  [{kind}] {a}  ||  {b}")
    print(f"     -> {'PASS' if t3 else 'FAIL'}（正例期望>0.6，负例期望<0.6）")

    if torch.cuda.is_available():
        print(f"\n峰值显存: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MiB")

    ok = t1 and t2 and t3
    print("=" * 60)
    print("RESULT:", "ALL PASS" if ok else "HAS FAILURE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
