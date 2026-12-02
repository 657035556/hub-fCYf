# week08 · 基于 Qwen3-Embedding-0.6B 的文本匹配（第八周作业）

> 把课程里以 `bert-base-chinese` 为基座的「双塔 + 交互 + 阈值」实验，
> 整体迁移到 **Qwen3-Embedding-0.6B** 上，并按
> **单体 → 组合 → FAQ 检索 → LoRA 域迁移** 四级递进做完整对比。

完整设计、实验编号、指标口径、踩坑记录见 **[`../第八周作业项目文档.md`](../第八周作业项目文档.md)**。
本文件只讲「怎么跑」。

---

## 一、这个项目在做什么

| 层级 | 实验 | 一句话 |
|---|---|---|
| 基座 | M0/M1 | Qwen3 接入 + 3 项正确性自测（T1/T2/T3） |
| 单体 | E1 | 零样本双塔（不训练），同时做指令前缀消融 |
| 单体 | E2 / E3 | 双塔 + CosineEmbeddingLoss / TripletLoss（batch 内难负例） |
| 单体 | E4 | CrossEncoder（两句拼接 + 末位 token + 分类头） |
| 组合 | E5a / E5b | 双塔向量直接判定（各自重标阈值） |
| 组合 | E6 | 双塔召回 Top-K → CrossEncoder 精排（K 扫描） |
| 检索 | E7 | FAQ 检索：通用库 + 金融库 × 三种方案 |
| 迁移 | S1 / S2 / S3 | LCQMC（通用）→ BQ（金融）LoRA 续训，及混合对照 |

---

## 二、环境

```powershell
# 实测可用组合（RTX 3060 Ti 8GB / Windows）
python -m pip install -U "transformers>=4.51.3" peft accelerate
# 已装：torch 2.11.0+cu128 / transformers 5.24.1 / peft 0.22.0 / accelerate 1.16.0
```

模型放 `pretrain_models/Qwen3-Embedding-0.6B/`（需含 `model.safetensors`）。
`common/qwen3_match.py` 会从脚本位置向上逐级查找，找不到会给出全部候选路径。

> **不要在 8 GB 卡上把 batch 开到 32**：会贴显存上限触发换页，单步慢 10 倍且不报错。默认已设 `batch 16 + grad_accum 2`（等效 batch 32）。

---

## 三、快速开始

```powershell
# 0) 基座自测（必须先过，T1 会抓出 padding/position_ids 错误）
python code\common\verify_base.py

# 1) E1 零样本 + 指令前缀消融
python code\eval\eval_qwen3.py --mode zeroshot --prompt_mode none  --tag e1_none  --max_length 96
python code\eval\eval_qwen3.py --mode zeroshot --prompt_mode both  --tag e1_both  --max_length 96
python code\eval\eval_qwen3.py --mode zeroshot --prompt_mode query --tag e1_query --max_length 96

# 2) 单体训练（E2 / E3 / E4）
python code\biencoder\train_qwen3.py    --loss cosine  --epochs 3
python code\biencoder\train_qwen3.py    --loss triplet --epochs 3
python code\crossencoder\train_qwen3.py --epochs 3

# 3) 组合 + 检索评测（E5 / E6 / E7 + 汇总表）
powershell -ExecutionPolicy Bypass -File code\run_evals.ps1

# 4) 域迁移（S1 / S2 / S3）
powershell -ExecutionPolicy Bypass -File code\lora\run_transfer.ps1
```

所有脚本都支持 `--tag`，产物按 `<method>_<tag>_*` 命名，互不覆盖。

---

## 四、目录

```
week08/
├─ 第八周作业项目文档.md          ← 设计与结论（先看这个）
├─ pretrain_models/Qwen3-Embedding-0.6B/
├─ data/faq/                     ← 本次新造的 FAQ 库（通用 120 + 金融 120）
│   ├─ faq_general.json  faq_finance.json
│   └─ query_general.jsonl  query_finance.jsonl
└─ code/
   ├─ common/
   │   ├─ model.py  data.py  metrics.py  threshold.py  log_utils.py   ← 课程原样 BERT 版
   │   ├─ qwen3_match.py        ← 新增：Qwen3 双塔/交互 + LoRA
   │   ├─ qwen3_data.py         ← 新增：数据集 / batch 内难负例 / 评估
   │   ├─ verify_base.py        ← 新增：T1/T2/T3 自测
   │   ├─ profile_step.py       ← 新增：单步耗时拆解（定位性能问题用）
   │   └─ plot_style.py         ← 新增：中文字体
   ├─ biencoder/train_qwen3.py     ← 新增：E2/E3
   ├─ crossencoder/train_qwen3.py  ← 新增：E4
   ├─ eval/
   │   ├─ eval_qwen3.py         ← 新增：零样本/双塔/交互统一评测
   │   ├─ eval_cascade.py       ← 新增：E6 级联 + K 扫描
   │   └─ summarize_results.py  ← 新增：汇总结论表
   ├─ faq/eval_faq.py           ← 新增：E7 两库 × 三方案
   ├─ tools/                    ← 新增：FAQ 校验、混合数据
   ├─ lora/run_transfer.ps1     ← 新增：S1/S2/S3
   ├─ run_evals.ps1             ← 新增：评测流水线
   ├─ data/                     ← 课程提供的数据集（未改动）
   └─ outputs/
       ├─ logs/                 ← 只有我跑出来的结果（2026-12-01 之后）
       ├─ checkpoints/          ← LoRA adapter
       ├─ figures/
       ├─ SUMMARY.md            ← 自动汇总表
       └─ _course_reference/    ← 课程原始产物（只读参照，不是我跑的）
```

---

## 五、结果在哪看

| 想看什么 | 看哪 |
|---|---|
| 一次训练的完整过程 | `outputs/logs/<method>_train.json` + `_steps.jsonl` + `_console.log` |
| 所有实验横向对比 | `outputs/SUMMARY.md`（`summarize_results.py` 自动生成） |
| 相似度分布 | `outputs/figures/*_sim_dist.png` |
| FAQ 检索指标 | `outputs/logs/faq_*_eval.json` |
| 课程基线（4 层 BERT） | `outputs/_course_reference/README.md` |

---

## 六、三条必须记住的口径

1. **只报 F1(weighted) 等于夸大能力**。AFQMC 负例占 69%，全判「不相似」就有 0.69 Acc。必须 Acc / F1(w) / **F1(pos)** 三列同报。
2. **阈值是搜出来的，且随模型/数据漂**。换 checkpoint、换数据集、换 loss 都要重标；报告里要写「这个阈值在哪个集合上标的」。
3. **训练预算要一致**。拿 1 epoch 的结果比 3 epoch 的，只会得出「欠训练」的假结论。

---

## 七、已知的坑（都在这台机器上真实踩过）

| 坑 | 现象 | 修法 |
|---|---|---|
| 左 padding 取错末位 | 同句在 batch 内 vs 单独编码，余弦差 0.129 | `mask.cumsum(1).argmax(1)` |
| 左 padding 未修正 position_ids | 同上 | `(mask.cumsum(-1)-1).clamp(0)` |
| bs=32 贴显存上限 | 不报错，单步慢 10 倍 | `batch 16 + grad_accum 2` |
| 动态 padding + pin_memory | 私有内存涨到 9.5 GB 被换页，越跑越慢 | 固定 padding + 关 `pin_memory` + 每 epoch `empty_cache()` |
| 图表中文变方块 | Glyph missing | `common/plot_style.py` 设中文字体 |

> 这四个坑里，前两个和第四个都会**静默出错**（不报错、指标看着还正常）。
> `verify_base.py` 与 `profile_step.py` 就是为了让它们早点暴露才写的。
