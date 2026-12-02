# 课程提供的参考基线（**不是我跑出来的结果**）

这个目录是从课程交付包 `week8-文本匹配/code/outputs/` 原样搬过来的，作用只有两个：

1. **口径参照**：`method_comparison.json` 里的数字是课程用 4 层 `bert-base-chinese`、
   同口径复评得到的，用来判断「Qwen3 + LoRA 的结果量级是否正常」。
2. **反例参照**：课程 `logs/README.md` 里记录的三个坑（F1(weighted) 托底、训练预算不一致、
   阈值在评估集上重搜），是本次实验刻意规避的对象。

## 为什么单独放一个目录

这些 json 的字段和我的实验结果**完全同名**（`biencoder_cosine_train.json`、
`crossencoder_eval.json` …），如果混在 `outputs/logs/` 里，任何汇总脚本
（包括 `eval/summarize_results.py`）都会把它们当成我的实验扫进去，
最终报告就会出现「拿课程结果冒充自己结果」的问题。

因此按来源隔离：
- `outputs/logs/` 与 `outputs/figures/` —— **只有我在 2026-12-01 之后跑出来的**
- `outputs/_course_reference/` —— 课程原始产物，只读参照

## 内容清单（时间戳均为课程打包时：2026-11-23 / 11-25 / 4-21）

| 文件 | 内容 |
|---|---|
| `logs/biencoder_cosine_*` | 4 层 BERT + CosineEmbeddingLoss：train/steps/console/eval |
| `logs/biencoder_triplet_*` | 4 层 BERT + TripletLoss 同上 |
| `logs/crossencoder_*` | 4 层 BERT CrossEncoder 同上 |
| `logs/bm25_*` `edit_distance_*` `tfidf_svm_*` | 三个词面基线 |
| `logs/baseline_eval.json` | 三个基线合并结果 |
| `logs/method_comparison.json` | 三路同口径复评（**项目文档 §11 引用的参考数字出处**） |
| `logs/_full_rerun_master.log` | 课程全量重跑总控日志 |
| `logs/README.md` | 课程对「日志三件套」的原始说明 |
| `figures/*.png` | 课程生成的分布图 / 对比柱状图 / badcase 图 |

## 参考数字（4 层 BERT，AFQMC validation）

| 方法 | Acc | F1(w) | F1(pos) | 阈值 |
|---|---:|---:|---:|---:|
| BiEncoder(Cosine) | 0.6830 | 0.6685 | 0.4144 | 0.55 |
| BiEncoder(Triplet) | 0.6571 | 0.6581 | 0.4527 | 0.80 |
| CrossEncoder | 0.6863 | 0.6620 | 0.3760 | — |

> 我的 Qwen3 实验数字见 `outputs/logs/*qwen3*`，最终汇总见 `outputs/SUMMARY.md`。
> **两套数字不可混用**：基座不同（4 层 BERT vs 0.6B Qwen3）、训练方式不同（全参 vs LoRA）。
