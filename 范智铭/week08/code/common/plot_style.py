# -*- coding: utf-8 -*-
"""
matplotlib 中文字体设置（Windows）

为什么单独抽出来：
  matplotlib 默认字体 DejaVu Sans 没有中文字形，图上的中文会变成方块（Glyph missing）。
  课程 `common/metrics.py` 的绘图函数是原样复用的，不能改它，所以在这里统一设一次
  全局 rcParams —— 只要在 import matplotlib 之后、调用绘图之前执行即可。

用法：
  from common.plot_style import setup_cn_font
  setup_cn_font()
"""

import matplotlib


def setup_cn_font():
    """按优先级挑一个系统里有的中文字体"""
    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",     # Win10/11 自带
        "SimHei",              # 黑体
        "SimSun",              # 宋体
        "DejaVu Sans",         # 兜底（无中文，至少不报错）
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False   # 负号正常显示
    return matplotlib.rcParams["font.sans-serif"][0]


if __name__ == "__main__":
    from matplotlib import font_manager
    name = setup_cn_font()
    print("使用字体:", name)
    available = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Microsoft YaHei", "SimHei", "SimSun"):
        print(f"  {cand}: {'有' if cand in available else '无'}")
