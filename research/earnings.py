"""大涨之后，业绩跟上的和没跟上的有什么不同。用法：python research/earnings.py（先运行 borrowed.py 生成行情缓存）

财报来自 SEC 官方接口（data.sec.gov），只在公布日的下一个交易日起使用。检验方式在看结果之前定好：
强势股 = 半年涨 30% 以上；业绩跟上 = 最近一季营收同比增 10% 以上、增速高于上一季、净利润同比增加；其余为没跟上。
"""
import json
import warnings

import numpy as np
import pandas as pd

import borrowed as b
from data import CACHE

warnings.filterwarnings("ignore")
FOLDER = CACHE / "fin"


def quarters(tags):
    """{季度结束日: (数值, 公布日)}。第四季度用全年减前三季度；同一期间取最早公布的数值，避免用到后来的更正。"""
    out = {}
    for rows in tags.values():
        first = {}
        for start, end, value, filed, _ in sorted(rows, key=lambda x: x[3]):
            first.setdefault((start, end), (value, filed))
        length = lambda k: (pd.Timestamp(k[1]) - pd.Timestamp(k[0])).days
        found = {k[1]: v for k, v in first.items() if 80 <= length(k) <= 100}
        for (start, end), (value, filed) in first.items():
            if 350 <= length((start, end)) <= 380 and end not in found:
                nine = [v for k, v in first.items() if k[0] == start and 255 <= length(k) <= 290]
                if nine:
                    found[end] = (value - nine[0][0], filed)
        for end, v in found.items():
            out.setdefault(end, v)
    return out


def growth(series):
    """{季度结束日: (同比变化额, 去年同期, 公布日)}"""
    ends = {pd.Timestamp(e): v for e, v in series.items()}
    out = {}
    for e, (value, filed) in ends.items():
        before = [v for d, v in ends.items() if 350 <= (e - d).days <= 380]
        if before:
            out[e] = (value - before[0][0], before[0][0], filed)
    return out


def panel():
    """每个交易日当时已公布的最新一季：营收同比、增速变化、净利润同比变化（占去年营收）。"""
    shape = b.C.shape
    now, faster, profit = (np.full(shape, np.nan) for _ in range(3))
    for path in FOLDER.glob("*.json"):
        s = path.stem
        if s not in b.AT:
            continue
        raw = json.loads(path.read_text())
        rev, ni = growth(quarters(raw["rev"])), growth(quarters(raw["ni"]))
        events = []
        for e, (change, base, filed) in rev.items():
            last = [v for d, v in rev.items() if 80 <= (e - d).days <= 100]
            if base > 0 and last and last[0][1] > 0 and e in ni:
                g = change / base
                events.append((max(filed, ni[e][2]), e, g, g - last[0][0] / last[0][1], ni[e][0] / base))
        newest = pd.Timestamp("1990-01-01")
        for filed, e, g, a, p in sorted(events):
            if e <= newest:
                continue
            newest = e
            i = int(np.searchsorted(b.DAYS, filed, side="right"))
            j = min(len(b.DAYS), i + 140)  # 太久没有新财报就视为缺失
            now[i:, b.AT[s]], faster[i:, b.AT[s]], profit[i:, b.AT[s]] = np.nan, np.nan, np.nan
            now[i:j, b.AT[s]], faster[i:j, b.AT[s]], profit[i:j, b.AT[s]] = g, a, p
    return now, faster, profit


def t(x):
    return x.mean() / x.std() * len(x) ** 0.5


def line(x):
    x = pd.Series(x).dropna()
    a, z = x[x.index < "2019"], x[x.index >= "2019"]
    return f"每月 {x.mean():+.2%} t {t(x):+.1f}（前 {a.mean():+.2%} t {t(a):+.1f}，后 {z.mean():+.2%} t {t(z):+.1f}）"


def main():
    now, faster, profit = panel()
    c, days = b.c, b.DAYS
    print("## 五只股票当时已公布的财报")
    for s, day, note in (("SNDK", "2025-10-01", "之后涨约 18 倍"), ("MU", "2025-09-02", "之后涨约 9 倍"), ("INTC", "2026-06-22", "之后跌 64%"), ("GOOGL", "2026-05-13", "之后跌 35%"), ("NVDA", "2026-10-06", "之后跌 50%")):
        i, j = days.get_loc(day), b.AT[s]
        print(f"  {s} {day}（{note}）：营收同比 {now[i, j]:+.0%}，比上一季 {faster[i, j] * 100:+.0f} 个百分点，净利润同比变化占营收 {profit[i, j]:+.0%}")
    ok = b.inside([x | y for x, y in zip(b.SPX, b.NDX)])
    past = np.full(c.shape, np.nan)
    past[126:] = c[126:] / c[:-126] - 1
    have = ok & ~np.isnan(now)
    good = have & (now >= 0.10) & (faster > 0) & (profit > 0)
    strong = ok & (past >= 0.30)
    months = [i for i in range(b.FIRST, len(days) - 1) if days[i][:7] != days[i - 1][:7]]
    print(f"\n## 覆盖：有财报数据的成分股占比 {np.mean([have[i].sum() / ok[i].sum() for i in months]):.0%}；强势股里业绩跟上的占 {(strong & good).sum() / (strong & have).sum():.0%}")
    gaps, sides = {}, {"跟上": {}, "没跟上": {}, "全部强势": {}, "全部成分": {}}
    for i, j in zip(months, months[1:]):
        r = c[j] / c[i] - 1
        pool = {"跟上": strong[i - 1] & good[i - 1], "没跟上": strong[i - 1] & have[i - 1] & ~good[i - 1], "全部强势": strong[i - 1] & have[i - 1], "全部成分": have[i - 1]}
        means = {k: np.nanmean(r[m]) if m.sum() >= 3 else np.nan for k, m in pool.items()}
        for k, v in means.items():
            sides[k][days[i][:7]] = v
        gaps[days[i][:7]] = means["跟上"] - means["没跟上"]
    print("\n## 每月换一次，等权")
    for k, v in sides.items():
        x = pd.Series(v)
        x = x - pd.Series(sides["全部成分"]) if k != "全部成分" else x
        print(f"  {k}{'' if k == '全部成分' else ' 减 全部成分'}：{line(x)}")
    print(f"  跟上 减 没跟上：{line(gaps)}")
    rows = np.arange(b.FIRST, len(days) - 126, 5)
    print("\n## 之后会不会崩（三个月跌 35% 以上）、会不会暴涨（半年涨 80% 以上）")
    for k, m in (("跟上", strong & good), ("没跟上", strong & have & ~good)):
        text = []
        for half in (rows[days[rows] < "2019"], rows[days[rows] >= "2019"]):
            f = m[half]
            up, down = (c[half + 126] / c[half] - 1)[f], (c[half + 63] / c[half] - 1)[f]
            text.append(f"{f.sum()} 次 暴跌 {np.mean(down <= -0.35):.1%} 暴涨 {np.mean(up >= 0.8):.1%} 半年平均 {np.nanmean(up):+.1%} 中位 {np.nanmedian(up):+.1%}")
        print(f"  {k}：", " || ".join(text))
    print("\n## 用在规则上：半年涨幅最高的 10 只，每月换")
    inn = b.inside(b.NDX)
    for title, base in (("纳指 100", inn), ("标普 500 加纳指 100", ok)):
        for k, m in (("不看业绩", base), ("只买业绩跟上的", base & good), ("只买营收增 10% 以上的", base & have & (now >= 0.1)), ("只排除业绩没跟上的（缺数据的保留）", base & ~(have & ~good))):
            orders = {i - 1: [x for x in np.argsort(-np.where(m[i - 1] & (past[i - 1] > 0), past[i - 1], -9))[:10] if m[i - 1, x] and past[i - 1, x] > 0] for i in months}
            curve, used, n = b.simulate(orders, slots=10, sell_missing=10)
            s = b.stats(curve)
            print(f"  {title} {k}：年化 {s[0]:.1%} 回撤 {s[1]:.1%} 夏普 {s[2]:.2f}（前 {s[3]:.2f} 后 {s[4]:.2f}） 仓位 {used:.0%}")


if __name__ == "__main__":
    main()
