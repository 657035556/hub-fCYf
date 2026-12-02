# -*- coding: utf-8 -*-
"""
Qwen3-Embedding-0.6B 文本匹配模型：BiEncoder / CrossEncoder + LoRA

与课程 `common/model.py` 的关系：
  - `common/model.py` 是 BERT 版（BertModel + token_type_ids + cls/mean pooling），**原样保留**，
    保证课程基线可复现、可对照。
  - 本文件是 Qwen3 版，实现同一套语义（表示型 / 交互型），但按 decoder-only 模型的要求改写：
      * 无 token_type_ids
      * last-token 池化（该模型 1_Pooling/config.json 里 pooling_mode_lasttoken=true）
      * 左 padding + 修正 position_ids（否则 batch 内编码与单条编码不一致，实测余弦差 0.129）
      * 冻结主干 + LoRA

三个「必须这么写」的点（踩过的坑，改之前先看）：
  1. 左 padding：右 padding 时每行最后一位是 pad，last-token 会取到 pad。
  2. position_ids：左 padding 把真实 token 的 RoPE 位置整体推后，必须 cumsum 压平。
  3. 取末位 token 的索引：用 `mask.cumsum(1).argmax(1)`，**不能用** `mask.sum()-1`
     （后者只在右 padding 成立，左 padding 下会取到错位的位置）。
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# ── 路径 ──────────────────────────────────────────────────────────────────

QWEN3_EMB_DIR = "Qwen3-Embedding-0.6B"
PRETRAIN_DIR_NAME = "pretrain_models"

LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def find_model_dir(dir_name: str = QWEN3_EMB_DIR, extra_roots=None) -> Path:
    """从本文件所在目录向上逐级查找 pretrain_models/<dir_name>（必须含真实权重）"""
    here = Path(__file__).resolve()
    cands = [Path(r) / dir_name for r in (extra_roots or [])]
    cands += [p / "models" / dir_name for p in here.parents]
    cands += [p / PRETRAIN_DIR_NAME / dir_name for p in here.parents]
    for c in cands:
        if c.is_dir() and (any(c.glob("*.safetensors")) or (c / "pytorch_model.bin").exists()):
            return c
    raise FileNotFoundError(
        f"未找到本地模型 {dir_name}，已尝试：\n  " + "\n  ".join(str(c) for c in cands)
    )


# ── tokenizer / 张量工具 ──────────────────────────────────────────────────

def build_tokenizer(model_dir, padding_side: str = "left"):
    """左 padding 是 last-token 池化的前提"""
    tok = AutoTokenizer.from_pretrained(str(model_dir), padding_side=padding_side)
    tok.truncation_side = "right"
    return tok


def make_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    """把 pad 位压掉：真实 token 的位置从 0 连续排到 n-1"""
    return (attention_mask.long().cumsum(dim=1) - 1).clamp(min=0)


def last_token_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """取每行最后一个 mask=1 的 hidden（左/右 padding 通用）"""
    idx = attention_mask.cumsum(dim=1).argmax(dim=1)          # [B]
    return last_hidden[torch.arange(last_hidden.size(0), device=last_hidden.device), idx]


def pad_left(seqs, pad_id: int, target_len: int | None = None):
    """
    list[list[int]] → (input_ids, attention_mask)，左 padding

    target_len 给定时**固定**补到 target_len（而不是补到本 batch 最长）。
    为什么要固定长度（本项目踩过的坑）：
      动态长度下每步张量形状都在变，配合 pin_memory 会让锁页内存分配器缓存
      大量不同尺寸的块，进程私有内存一路涨到 9.5 GB 被换到页面文件，
      训练越跑越慢（实测 0.59 s/步 → 2.5 s/步）。固定长度后形状恒定，
      分配器完全复用，内存平稳。
    """
    max_len = target_len or max(len(s) for s in seqs)
    max_len = max(max_len, max((len(s) for s in seqs), default=1))
    ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        if not s:
            continue
        if len(s) > max_len:          # 兜底：截断到右侧
            s = s[:max_len]
        ids[i, max_len - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, max_len - len(s):] = 1
    return ids, mask


# ── LoRA 注入 ─────────────────────────────────────────────────────────────

def inject_lora(backbone, r: int = 16, alpha: int = 32, dropout: float = 0.05,
                target_modules=None):
    """冻结主干、只训练 LoRA 参数（全项目统一训练方式）"""
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules or LORA_TARGET_MODULES,
        bias="none",
        task_type=None,          # Qwen3Model 是纯 encoder 用途，不需要 CausalLM 头
    )
    return get_peft_model(backbone, cfg)


def count_params(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_m": round(total / 1e6, 2),
        "trainable_m": round(trainable / 1e6, 2),
        "trainable_pct": round(100.0 * trainable / max(total, 1), 3),
    }


# ── BiEncoder ─────────────────────────────────────────────────────────────

class Qwen3BiEncoder(nn.Module):
    """
    Siamese 双塔：共享同一 backbone（训练时共享同一 LoRA），两句分别 encode。

    forward 返回 (emb_a, emb_b)，各 [B, H]，已 L2 归一化。
    """

    def __init__(self, backbone, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)

    def encode(self, input_ids, attention_mask):
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=make_position_ids(attention_mask),
        )
        vec = last_token_pool(out.last_hidden_state, attention_mask)
        # 余弦在 fp32 上算：bf16 直接归一化会有可见抖动
        return F.normalize(self.dropout(vec.float()), p=2, dim=-1)

    def forward(self, batch_a, batch_b):
        return self.encode(**batch_a), self.encode(**batch_b)


# ── CrossEncoder ──────────────────────────────────────────────────────────

class Qwen3CrossEncoder(nn.Module):
    """
    交互型：两句拼成一个序列，取末位 hidden → 分类头。

    为什么取末位而不是首位：decoder-only 没有 [CLS]，末位 token 通过 causal attention
    已经看到前面所有 token（含第一句），是整段序列的语义汇聚点。
    """

    def __init__(self, backbone, dropout: float = 0.1, num_labels: int = 2):
        super().__init__()
        self.backbone = backbone
        hidden = backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=make_position_ids(attention_mask),
        )
        vec = last_token_pool(out.last_hidden_state, attention_mask)
        return self.classifier(self.dropout(vec.float()))      # [B, 2] logits


# ── 工厂：加载主干 + 可选 LoRA ────────────────────────────────────────────

def load_backbone(model_dir, use_lora: bool = True, r: int = 16, alpha: int = 32,
                  lora_dropout: float = 0.05, gradient_checkpointing: bool = False):
    backbone = AutoModel.from_pretrained(str(model_dir), dtype=torch.bfloat16)
    if gradient_checkpointing:
        backbone.gradient_checkpointing_enable()
    if use_lora:
        backbone = inject_lora(backbone, r=r, alpha=alpha, dropout=lora_dropout)
    return backbone


def build_biencoder(model_dir, use_lora: bool = True, r: int = 16, alpha: int = 32,
                    lora_dropout: float = 0.05, dropout: float = 0.1,
                    gradient_checkpointing: bool = False) -> Qwen3BiEncoder:
    backbone = load_backbone(model_dir, use_lora, r, alpha, lora_dropout,
                             gradient_checkpointing)
    model = Qwen3BiEncoder(backbone, dropout=dropout)
    info = count_params(model)
    print(f"模型: Qwen3BiEncoder  总参数 {info['total_m']}M  "
          f"可训练 {info['trainable_m']}M ({info['trainable_pct']}%)")
    return model


def build_crossencoder(model_dir, use_lora: bool = True, r: int = 16, alpha: int = 32,
                       lora_dropout: float = 0.05, dropout: float = 0.1,
                       gradient_checkpointing: bool = False) -> Qwen3CrossEncoder:
    backbone = load_backbone(model_dir, use_lora, r, alpha, lora_dropout,
                             gradient_checkpointing)
    model = Qwen3CrossEncoder(backbone, dropout=dropout)
    info = count_params(model)
    print(f"模型: Qwen3CrossEncoder  总参数 {info['total_m']}M  "
          f"可训练 {info['trainable_m']}M ({info['trainable_pct']}%)")
    return model


# ── 保存 / 加载（adapter + CrossEncoder 分类头） ──────────────────────────

def save_biencoder(model, out_dir):
    """双塔只存 LoRA adapter（约 20~40 MB）"""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(str(out_dir))
    return Path(out_dir)


def _enable_lora_grad(backbone):
    """
    让 LoRA 参数重新可训练。

    为什么必须有这一步：`PeftModel.from_pretrained` 加载出来的 adapter
    所有参数默认 requires_grad=False（它把模型当成「推理用的」）。
    直接拿去继续训会得到 "optimizer got an empty parameter list"
    —— 域迁移 S2（在 S1 的 adapter 上继续训）正好踩到这个坑。
    """
    n = 0
    for name, p in backbone.named_parameters():
        if "lora_" in name:
            p.requires_grad = True
            n += 1
    if n == 0:
        raise RuntimeError("没有找到任何 lora_ 参数，adapter 可能没加载成功")
    return n


def load_biencoder_adapter(model_dir, adapter_dir, dropout: float = 0.1):
    from peft import PeftModel

    backbone = AutoModel.from_pretrained(str(model_dir), dtype=torch.bfloat16)
    backbone = PeftModel.from_pretrained(backbone, str(adapter_dir))
    _enable_lora_grad(backbone)
    return Qwen3BiEncoder(backbone, dropout=dropout)


def save_crossencoder(model, out_dir):
    """
    CrossEncoder 要存两部分：
      - LoRA adapter（在 backbone 里）
      - 分类头权重（classifier 是新建的，不在 adapter 里，容易漏）
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(str(out_dir))
    torch.save(model.classifier.state_dict(), str(out_dir / "classifier.pt"))
    return out_dir


def load_crossencoder_adapter(model_dir, out_dir, dropout: float = 0.1):
    from peft import PeftModel

    out_dir = Path(out_dir)
    backbone = AutoModel.from_pretrained(str(model_dir), dtype=torch.bfloat16)
    backbone = PeftModel.from_pretrained(backbone, str(out_dir))
    _enable_lora_grad(backbone)
    model = Qwen3CrossEncoder(backbone, dropout=dropout)
    model.classifier.load_state_dict(torch.load(str(out_dir / "classifier.pt"),
                                                map_location="cpu"))
    return model
