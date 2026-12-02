# -*- coding: utf-8 -*-
"""
FAQ 数据质量校验（E7 前置）

subagent 自检过的项这里再独立验一遍 —— 数据是后面所有 FAQ 指标的基座，
一旦 question/paraphrase 映射错了，Recall@1 会整片失真，且很难从指标上看出来。

重点看两个「数据构造得对不对」的问题：
  1. paraphrase 是不是真的换了说法（用字符级 Jaccard 度量，而不是只看长度）
  2. 库外 query 是不是真的在库外（不能被某条 FAQ 的字面近似命中）

用法：python code/tools/check_faq_data.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # code/
FAQ_DIR = ROOT / "data" / "faq"


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def jaccard(a, b):
    """字符集合 Jaccard：粗但足够判断「是否只是换了标点」"""
    A, B = set(a), set(b)
    return len(A & B) / max(len(A | B), 1)


def check_domain(domain):
    data = json.load(open(FAQ_DIR / f"faq_{domain}.json", encoding="utf-8"))
    queries = load_jsonl(FAQ_DIR / f"query_{domain}.jsonl")
    items = data["items"]
    prefix = "GEN" if domain == "general" else "FIN"
    print(f"\n{'=' * 60}\n[{domain}] items={len(items)}  queries={len(queries)}")

    errs = []
    ids = [it["faq_id"] for it in items]
    if len(set(ids)) != len(ids):
        errs.append("faq_id 有重复")
    expect = [f"{prefix}-{i:04d}" for i in range(1, len(items) + 1)]
    if ids != expect:
        errs.append("faq_id 不连续")

    qs = [it["question"] for it in items]
    if len(set(qs)) != len(qs):
        errs.append("question 有重复")

    low_paraphrase = []
    for it in items:
        if len(it["paraphrases"]) != 3:
            errs.append(f"{it['faq_id']} paraphrases 不是 3 条")
        for p in it["paraphrases"]:
            j = jaccard(it["question"], p)
            if j > 0.85:
                low_paraphrase.append((it["faq_id"], round(j, 2), p))

    # query 映射
    gold = [q for q in queries if q["gold_faq_id"]]
    nulls = [q for q in queries if not q["gold_faq_id"]]
    qmap = {it["faq_id"]: it for it in items}
    bad = 0
    for q in gold:
        it = qmap.get(q["gold_faq_id"])
        if it is None or q["query"] not in it["paraphrases"]:
            bad += 1
    if bad:
        errs.append(f"{bad} 条有正解 query 的 query 不在对应 paraphrase 里")

    # 库外 query 的「字面最近邻」
    all_text = qs + [p for it in items for p in it["paraphrases"]]
    max_j = []
    for q in nulls:
        max_j.append(max(jaccard(q["query"], t) for t in all_text))

    print(f"  有正解 query={len(gold)}  库外 query={len(nulls)}")
    print(f"  paraphrase 与 question 的 Jaccard: "
          f"max={max(jaccard(it['question'], p) for it in items for p in it['paraphrases']):.2f}  "
          f">0.85 的条数={len(low_paraphrase)}")
    print(f"  库外 query 的字面最近邻 Jaccard: max={max(max_j):.2f}  mean={sum(max_j)/len(max_j):.2f}")
    print(f"  category 数={len({it['category'] for it in items})}: "
          f"{sorted({it['category'] for it in items})}")
    print(f"  question 字数 min/max="
          f"{min(len(q) for q in qs)}/{max(len(q) for q in qs)}")

    if errs:
        print("  [FAIL] " + "; ".join(errs))
        return False
    print("  [OK] 结构校验通过")

    print(f"  样例 {items[0]['faq_id']}: {items[0]['question']}")
    for p in items[0]["paraphrases"]:
        print(f"     ↳ {p}")
    print(f"  库外样例: {nulls[0]['query']}")
    return True


if __name__ == "__main__":
    ok = check_domain("general") and check_domain("finance")
    print("\nRESULT:", "ALL OK" if ok else "HAS ISSUE")
    sys.exit(0 if ok else 1)
