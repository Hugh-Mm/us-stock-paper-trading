"""暴涨前、暴跌前的形态能不能公式化。用法：python research/patterns.py（先运行 borrowed.py 生成行情缓存）

暴涨：之后 126 个交易日涨 80% 以上；暴跌：之后 63 个交易日跌 35% 以上。股票池为当时的标普 500 加纳指 100。
公式是逻辑回归，只用 2011–2018 年拟合，在 2019 年以后检验。
"""
import warnings

import numpy as np
import pandas as pd

from borrowed import ATR, C, DAYS, H, L, MEAN, NDX, RSI, SPX, T, inside

warnings.filterwarnings("ignore")
V, R = T["dollars"].astype(float), T["returns"].astype(float)
FEATURES = {
    "半年涨幅": C / C.shift(126) - 1, "近一月涨幅": C / C.shift(21) - 1, "距一年高点": C / H.rolling(252, min_periods=126).max() - 1,
    "较 200 日线": C / C.rolling(200, min_periods=126).mean() - 1, "年化波动": R.rolling(63, min_periods=50).std() * 252 ** 0.5, "RSI": RSI,
    "成交额 1 月/半年": V.rolling(21).mean() / V.rolling(126, min_periods=100).mean(), "20 日箱体振幅": H.rolling(20).max() / L.rolling(20).min() - 1,
}
UP, DOWN = C.shift(-126) / C - 1, C.shift(-63) / C - 1


def cases():
    print("## 个股：暴涨或暴跌开始前一刻的样子（2025 年以来最大的一段）")
    for s, future, best in (("MU", UP, "idxmax"), ("SNDK", UP, "idxmax"), ("INTC", DOWN, "idxmin"), ("GOOGL", DOWN, "idxmin"), ("NVDA", DOWN, "idxmin")):
        day = getattr(future[s]["2025-01-01":].dropna(), best)()
        print(f"  {s} {day} 之后 {future[s][day]:+.0%} | " + " ".join(f"{k} {v[s][day]:.0f}" if k == "RSI" else f"{k} {v[s][day]:+.0%}" if k != "成交额 1 月/半年" else f"{k} {v[s][day]:.1f} 倍" for k, v in FEATURES.items()))


def sample():
    ok = inside([a | b for a, b in zip(SPX, NDX)])
    rows = np.arange(int(np.searchsorted(DAYS, "2011-02")), len(DAYS) - 126, 5)
    frame = pd.DataFrame({k: v.values[rows][ok[rows]] for k, v in FEATURES.items()})
    frame["day"] = np.repeat(DAYS.values[rows], ok[rows].sum(1))
    frame["up"], frame["down"] = UP.values[rows][ok[rows]], DOWN.values[rows][ok[rows]]
    return frame.replace([np.inf, -np.inf], np.nan).dropna()


def fit(x, y, steps=40):
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-x @ w))
        w += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 5 * np.eye(len(w)), x.T @ (y - p) - 5 * w)
    return w


def auc(score, y):
    rank = pd.Series(score).rank().values
    n = y.sum()
    return (rank[y].sum() - n * (n + 1) / 2) / (n * (~y).sum())


def main():
    cases()
    d = sample()
    names, early = list(FEATURES), (d.day < "2018-07").values  # 留出 126 天，避免标签跨到检验期
    late = (d.day >= "2019").values
    up, down = (d.up >= 0.8).values, (d.down <= -0.35).values
    print(f"\n## 总体：{len(d)} 个样本；暴涨占 {up.mean():.1%}（前 {up[early].mean():.1%} 后 {up[late].mean():.1%}），暴跌占 {down.mean():.1%}（前 {down[early].mean():.1%} 后 {down[late].mean():.1%}）")
    print("中位数        ", "  ".join(names))
    for label, m in (("全部", np.ones(len(d), bool)), ("暴涨前", up), ("暴跌前", down)):
        print(f"  {label}", "  ".join(f"{d[k][m].median():.2f}" for k in names))
    rank = d.groupby("day")[names].rank(pct=True).values - 0.5
    x = np.column_stack([np.ones(len(d)), rank, rank ** 2 - 1 / 12])
    scores = {}
    for label, y in (("暴涨", up), ("暴跌", down)):
        w = fit(x[early], y[early])
        s = scores[label] = x @ w
        top = pd.Series(s).groupby(d.day.values).rank(pct=True).values > 0.95
        print(f"\n## {label}公式：检验期区分度 AUC {auc(s[late], y[late]):.2f}；只用波动率 {auc(rank[late, names.index('年化波动')], y[late]):.2f}")
        print("  权重", {k: round(float(v), 1) for k, v in zip(names, w[1:])})
        m = top & late
        print(f"  检验期得分最高的 5%：之后暴涨 {up[m].mean():.1%}（平时 {up[late].mean():.1%}），暴跌 {down[m].mean():.1%}（平时 {down[late].mean():.1%}），"
              f"半年收益平均 {d.up[m].mean():+.1%} 中位 {d.up[m].median():+.1%}（平时 {d.up[late].mean():+.1%} / {d.up[late].median():+.1%}）")
    both = pd.Series(scores["暴涨"]).groupby(d.day.values).rank(pct=True).values - pd.Series(scores["暴跌"]).groupby(d.day.values).rank(pct=True).values
    top = pd.Series(both).groupby(d.day.values).rank(pct=True).values > 0.95
    for label, half in (("拟合期", early), ("检验期", late)):
        m = top & half
        print(f"  暴涨分减暴跌分最高的 5%，{label}：半年平均 {d.up[m].mean():+.1%}（平时 {d.up[half].mean():+.1%}）暴涨 {up[m].mean():.1%} 暴跌 {down[m].mean():.1%}")
    print("  两个公式得分的相关系数", round(float(np.corrcoef(scores["暴涨"], scores["暴跌"])[0, 1]), 2))
    like = {"像 MU、SNDK：强势、放量、在 200 日线上": (d["半年涨幅"] > 0.2) & (d["较 200 日线"] > 0.1) & (d["成交额 1 月/半年"] > 1.2) & (d["年化波动"] > 0.45),
            "像暴跌前：半年涨 50% 以上、离高点 5% 以内、RSI 65 以上": (d["半年涨幅"] > 0.5) & (d["距一年高点"] > -0.05) & (d["RSI"] > 65)}
    print("\n## 反过来数：同样形态之后发生了什么")
    for label, m in like.items():
        m = m.values
        print(f"  {label}：{m.sum()} 次，暴涨 {up[m].mean():.1%} 暴跌 {down[m].mean():.1%}，半年平均 {d.up[m].mean():+.1%} 中位 {d.up[m].median():+.1%}")


if __name__ == "__main__":
    main()
