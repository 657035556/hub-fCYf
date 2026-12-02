# -*- coding: utf-8 -*-
"""
结果汇总：把所有 train.json / eval.json 汇成两张 Markdown 表

为什么要脚本而不是手抄：
  本项目有 10+ 个实验，每个指标都要 Acc / F1(w) / F1(pos) 三件套。
  手抄一次就可能把 binary F1 当成 weighted F1 抄进表里（课程里踩过这个坑）。
  统一由脚本从原始 json 读，口径不可能错。

用法：python code/eval/summarize_results.py
产出：outputs/SUMMARY.md
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "outputs" / "logs"
OUT = ROOT / "outputs" / "SUMMARY.md"


def load_jsonl_fallback(p):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"  [skip] {p.name}: {e}")
        return None


def collect():
    trains, evals = [], []
    # 只收「正式实验」：排除调参/冒烟过程中的中间产物
    BAD = ("smoke", "prof", "fixchk", "_chk", "_A_lr", "_B_lr", "_C_lr", "_D_lr",
           "E_infonce", "cascade_")

    def mine(p):
        n = p.name
        if any(t in n for t in BAD):
            return False
        return ("qwen3" in n) or n.startswith("faq_")

    for p in sorted(LOG_DIR.glob("*_train.json")):
        if not mine(p):
            continue
        d = load_jsonl_fallback(p)
        if not d:
            continue
        eps = d.get("epochs") or []
        if not eps:
            continue
        best = max(eps, key=lambda e: e.get("val_f1_weighted", 0))
        trains.append({
            "method": d.get("method", p.stem),
            "epoch": best.get("epoch"),
            "acc": best.get("val_acc"),
            "f1w": best.get("val_f1_weighted"),
            "f1pos": best.get("val_f1_pos"),
            "thr": (best.get("extra") or {}).get("threshold"),
            "train_s": d.get("total_elapsed_s") or d.get("train_elapsed_s"),
            "peak_mb": d.get("peak_gpu_mb"),
            "params": d.get("params"),
            "argv": " ".join(d.get("argv", [])[1:]),
        })
    for p in sorted(LOG_DIR.glob("*_eval.json")):
        if not mine(p):
            continue
        d = load_jsonl_fallback(p)
        if not d:
            continue
        m = d.get("metrics", {})
        evals.append({
            "method": d.get("method", p.stem),
            "acc": m.get("accuracy"),
            "f1w": m.get("f1_weighted"),
            "f1pos": m.get("f1_pos"),
            "auc": m.get("auc"),
            "thr": m.get("threshold"),
            "sep": m.get("separation"),
            "recall@1": m.get("recall@1"),
            "mrr@10": m.get("mrr@10"),
            "false_hit": m.get("false_hit_rate"),
            "runtime_s": d.get("runtime_s"),
        })
    return trains, evals


def fmt(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    if isinstance(v, dict):
        return str(v.get("total_m", "—"))
    return str(v)


def main():
    trains, evals = collect()
    lines = ["# 实验结果汇总（自动生成）", "",
             f"来源：`outputs/logs/*_train.json` 与 `*_eval.json`　｜　共 "
             f"{len(trains)} 个训练实验、{len(evals)} 个评测实验", ""]

    lines += ["## 一、训练类实验（取 val_f1_weighted 最优的 epoch）", "",
              "| 方法 | best epoch | Acc | F1(w) | **F1(pos)** | 阈值 | 训练(s) | 峰值显存(MiB) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for t in sorted(trains, key=lambda x: -(x["f1pos"] or 0)):
        lines.append(f"| {t['method']} | {fmt(t['epoch'])} | {fmt(t['acc'])} | "
                     f"{fmt(t['f1w'])} | **{fmt(t['f1pos'])}** | {fmt(t['thr'])} | "
                     f"{fmt(t['train_s'], 0)} | {fmt(t['peak_mb'], 0)} |")

    lines += ["", "## 二、评测类实验", "",
              "| 方法 | Acc | F1(w) | **F1(pos)** | AUC | 阈值 | 分离度 | R@1 | MRR@10 | 误命中率 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for e in sorted(evals, key=lambda x: -(x["f1pos"] or 0)):
        lines.append(f"| {e['method']} | {fmt(e['acc'])} | {fmt(e['f1w'])} | "
                     f"**{fmt(e['f1pos'])}** | {fmt(e['auc'])} | {fmt(e['thr'])} | "
                     f"{fmt(e['sep'])} | {fmt(e['recall@1'])} | {fmt(e['mrr@10'])} | "
                     f"{fmt(e['false_hit'])} |")

    lines += ["", "> 口径提醒：F1(w) 会被多数类托底，**只看 F1(pos)** 才能判断「找出相似句」的能力。",
              "> 阈值均为该数据集上重新搜索所得，跨集比较请用 AUC / 分离度。", ""]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"已写出 {OUT}（{len(trains)} 训练 / {len(evals)} 评测）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
