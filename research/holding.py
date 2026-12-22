"""“不爆仓就一直拿”的回测。用法：python research/holding.py（先运行 borrowed.py 生成行情缓存）

每个月初买入一次，之后不加仓、不调仓、不卖出；杠杆部分每年付 4% 利息，按每日最低价检查强平（维持保证金 1.25%）。
"""
import warnings

import numpy as np
import pandas as pd

import borrowed as b
from trader import rules

warnings.filterwarnings("ignore")
C, LOW, Q = b.C.ffill().values, b.L.ffill().values, b.QQQ.values
OK = b.inside(b.NDX)
MONTHS = [i for i in range(b.FIRST, len(b.DAYS)) if b.DAYS[i][:7] != b.DAYS[i - 1][:7]]
HOT = "NVDA TSLA AAPL MSFT GOOGL AMZN META NFLX AMD AVGO MU INTC QCOM ADBE PLTR".split()


def held(price, low, i, days, leverage):
    """返回期末权益是本金的几倍；爆仓为 0。"""
    debt = (leverage - 1) / leverage * price[i] * 1.04 ** (np.arange(1, days + 1) / 252)
    if leverage > 1 and (low[i + 1:i + days + 1] * 0.9875 <= debt).any():
        return 0.0
    return leverage * (price[i + days] - (debt[-1] if leverage > 1 else 0)) / price[i]


def main():
    print("## 热门股：任意月份买入，拿 3 年（中位数几倍 / 爆仓比例）")
    days = 756
    for s in HOT:
        p, l = C[:, b.AT[s]], LOW[:, b.AT[s]]
        starts = [i for i in MONTHS if i + days < len(C) and p[i] == p[i]]
        row = []
        for k in (1, 2, 3, 5):
            m = np.array([held(p, l, i, days, k) for i in starts])
            row.append(f"{k} 倍 {np.median(m):5.2f} / {np.mean(m == 0):4.0%}")
        one = np.array([held(p, l, i, days, 1) for i in starts])
        beat = np.mean([x > Q[i + days] / Q[i] for x, i in zip(one, starts)])
        print(f"  {s:<6} {len(starts):>3} 次 | " + " | ".join(row) + f" | 最差 {one.min():.2f} 倍，跑赢 QQQ {beat:.0%}")
    print("\n## 纳指 100 全部成分股，拿 3 年")
    for k in (1, 2, 3, 5):
        m = np.array([held(C[:, j], LOW[:, j], i, days, k) for i in MONTHS if i + days < len(C) for j in np.flatnonzero(OK[i]) if C[i, j] == C[i, j]])
        print(f"  {k} 倍：平均 {m.mean():.2f} 倍 中位 {np.median(m):.2f} 倍 爆仓 {np.mean(m == 0):.0%} 亏钱 {np.mean(m < 1):.0%}")
    found = b.picks([i - 1 for i in MONTHS])
    peak = b.C.ffill().rolling(252, min_periods=126).max().values
    money = b.T["dollars"].astype(float).rolling(21).mean().values
    past = np.full(C.shape, np.nan)
    past[126:] = C[126:] / C[:-126] - 1
    kinds = {
        "追强 10 只": lambda t: found[t]["strong"][:10], "求稳 10 只": lambda t: found[t]["steady"][:10], "买回调 10 只": lambda t: found[t]["dip"][:10],
        "成交最热的 10 只": lambda t: [j for j in np.argsort(-np.where(OK[t], np.nan_to_num(money[t]), -1))[:10]],
        "最热里半年跌得最多的 5 只": lambda t: sorted([j for j in np.argsort(-np.where(OK[t], np.nan_to_num(money[t]), -1))[:20] if past[t, j] == past[t, j]], key=lambda j: past[t, j])[:5],
        "已经腰斩的股票": lambda t: [j for j in np.flatnonzero(OK[t]) if C[t, j] <= 0.5 * peak[t, j]],
        "全部成分股": lambda t: list(np.flatnonzero(OK[t])),
    }
    print("\n## 买一篮子不卖，1 倍，和同期 QQQ 比")
    for name, kind in kinds.items():
        text = []
        for years in (1, 3, 5):
            days, mine, bench = 252 * years, [], []
            for i in MONTHS:
                chosen = [j for j in kind(i - 1) if C[i, j] == C[i, j]] if i + days < len(C) else []
                if chosen:
                    mine.append(np.mean(C[i + days, chosen] / C[i, chosen]))
                    bench.append(Q[i + days] / Q[i])
            mine, bench = np.array(mine), np.array(bench)
            text.append(f"{years} 年 中位 {np.median(mine):.2f} 倍（QQQ {np.median(bench):.2f}） 胜率 {np.mean(mine > bench):.0%} 最差 {mine.min():.2f}")
        print(f"  {name}：" + " | ".join(text))
    print("\n## 2011 年 2 月各投 1 万，一直不卖到现在")
    i = MONTHS[0]
    for name, kind in list(kinds.items())[:4] + [("全部成分股", kinds["全部成分股"])]:
        chosen = [j for j in kind(i - 1) if C[i, j] == C[i, j]]
        x = C[-1, chosen] / C[i, chosen]
        print(f"  {name}：{x.mean():.1f} 倍，其中最好一只 {b.NAMES[chosen[int(np.argmax(x))]]} {x.max():.0f} 倍，去掉它 {np.delete(x, np.argmax(x)).mean():.1f} 倍")
    print(f"  QQQ：{Q[-1] / Q[i]:.1f} 倍")


if __name__ == "__main__":
    main()
