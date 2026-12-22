"""标普 500、纳指 100、道指 30 里半年涨幅最强的 5%。用法：python research/indexes.py [--download]

每个月只用当时在指数里的股票（membership.json），避免用今天的成分股回测过去。
成分来源：github.com/fja05680/sp500、github.com/jmccarrell/n100tickers（均为 MIT 许可），道指按公开调整记录整理。
"""
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import data
from data import CACHE, HERE

SHARE, LOOKBACK, COST, FUNDING, SPLIT = 0.05, 126, 0.0007, 0.04, "2019"
LISTS = json.loads((HERE / "membership.json").read_text("utf-8"))
TITLES = {"sp500": "标普 500", "nasdaq100": "纳指 100", "dow30": "道指 30"}
data.UNIVERSE["code"] = {**LISTS["code"], **data.UNIVERSE["code"]}


def prepare():
    calendar = data.load("qfq", "SPY").index
    names, returns, price = [], {}, {}
    for s in sorted(LISTS["code"]):
        if not (CACHE / "hfq" / f"{s}_4.json").exists():
            continue
        part = data.clean(s, calendar)
        if part is not None:
            returns[s], price[s] = part["returns"], part["price"]
    r, p = (pd.DataFrame(x).reindex(calendar) for x in (returns, price))
    pd.to_pickle((r, p), CACHE / "indexes.pkl")
    return r, p


def members(index, days):
    """返回每个交易日的成分股集合。"""
    dates, sets = zip(*LISTS["members"][index])
    return [frozenset(sets[i - 1]) for i in np.searchsorted(dates, days, side="right")]


def backtest(r, p, index, share=SHARE, top=None, funding=FUNDING):
    """返回 (策略净值, 成分等权净值, 每月持仓, 每月有行情的成分占比)。"""
    days, names = r.index, list(r)
    column = {s: i for i, s in enumerate(names)}
    p = p.ffill(limit=3)  # 数据源有两天（2012-06-29、2014-07-16）几乎全部缺失
    level = (1 + r.fillna(0)).cumprod().where(p.notna())
    past = (level / level.shift(LOOKBACK) - 1).values
    moves, listed, inside = r.fillna(0).values, p.notna().values, members(index, days)
    gaps = np.diff(pd.to_datetime(days).values).astype("timedelta64[D]").astype(int)
    first = int(np.searchsorted(days, "2011-02"))
    w, e = np.zeros(len(names)), np.zeros(len(names))
    a, b, held, covered = [1.0], [1.0], {}, {}
    for t in range(first, len(days) - 1):
        paid = 0.0
        if days[t][:7] != days[t - 1][:7]:
            live = [column[s] for s in inside[t - 1] if s in column and listed[t - 1, column[s]] and listed[t, column[s]]]
            covered[days[t]] = len(live) / len(inside[t - 1])
            known = [i for i in live if not np.isnan(past[t - 1, i])]
            n = top or math.ceil(len(known) * share)
            chosen = [i for i in sorted(known, key=lambda i: -past[t - 1, i])[:n] if past[t - 1, i] > 0]
            target = np.zeros(len(names))
            target[chosen] = 1 / n
            paid, w = COST * np.abs(target - w).sum(), target
            e = np.zeros(len(names))
            e[live] = 1 / len(live)
            held[days[t]] = [names[i] for i in chosen]
        cost = funding * gaps[t] / 365
        for book, x, fee in ((a, w, paid), (b, e, 0.0)):
            book.append(book[-1] * (1 + x @ moves[t + 1] - x.sum() * cost - fee))
        w = w * (1 + moves[t + 1]) / (1 + w @ moves[t + 1])
        e = e * (1 + moves[t + 1]) / (1 + e @ moves[t + 1])
    curve = lambda x: pd.Series(x[1:], days[first + 1:])
    return curve(a), curve(b), held, covered


def measure(c):
    d = c.pct_change().dropna()
    annual = lambda x: (x.iloc[-1] / x.iloc[0]) ** (252 / (len(x) - 1)) - 1
    return annual(c), (c / c.cummax() - 1).min(), d.mean() / d.std() * 252 ** 0.5, annual(c[c.index < SPLIT]), annual(c[c.index >= "2018-12-31"])


def text(c):
    m = measure(c)
    return f"年化 {m[0]:6.1%} 回撤 {m[1]:6.1%} 夏普 {m[2]:.2f} | 前段 {m[3]:6.1%} 后段 {m[4]:6.1%}"


def ranking(r, p, index):
    """最近一个收盘日的排名：[(代码, 半年涨幅)]。"""
    level = (1 + r.fillna(0)).cumprod().where(p.notna())
    now = (level.iloc[-1] / level.shift(LOOKBACK).iloc[-1] - 1)[p.iloc[-1].notna()].dropna()
    inside = members(index, r.index)[-1]
    return now[[s for s in now.index if s in inside]].sort_values(ascending=False), len(inside)


def main():
    if "--download" in sys.argv:
        for kind in ("qfq", "hfq"):
            (CACHE / kind).mkdir(parents=True, exist_ok=True)
        jobs = [(k, s, i) for s in [*LISTS["code"], "SPY"] for k in ("qfq", "hfq") for i in range(len(data.WINDOWS))]
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(data.fetch, jobs))
    r, p = prepare()
    print("有行情的股票", r.shape[1])
    for index, title in TITLES.items():
        a, b, held, covered = backtest(r, p, index)
        c = pd.Series(covered)
        print(f"\n## {title}：有行情的成分占比 2011 年 {c[c.index < '2012'].mean():.0%}，2019 年 {c['2019':'2020'].mean():.0%}，今年 {c['2026':].mean():.0%}")
        print("  前 5%   ", text(a))
        print("  成分等权", text(b))
        table, size = ranking(r, p, index)
        n = math.ceil(len(table) * SHARE)
        print(f"  现在前 {n} 名", ", ".join(f"{s} {v:+.0%}" for s, v in table.iloc[:n].items()))
        for s in ("SNDK", "MU"):
            if s in table.index:
                print(f"  {s} 第 {list(table.index).index(s) + 1} 名（共 {len(table)}）{table[s]:+.0%}；历史入选 {sum(s in x for x in held.values())} 个月，"
                      f"最近 {[d[:7] for d, x in held.items() if s in x][-14:]}")


if __name__ == "__main__":
    main()
