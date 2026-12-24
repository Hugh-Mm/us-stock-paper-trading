"""减仓条件分析：哪些条件真的有用，现在的减仓规则经不经得起推翻。用法：python research/conditions.py（先运行 borrowed.py）

一、换市场：没有 VIX 的市场用“近 21 天实际波动在历史里的排位”代替，看“弱且波动中等就空仓”是不是普遍有效。
二、20 种条件：在大盘弱和强的时候，条件成立与不成立，之后 3 个月差多少，分三个年代看方向是否一致。
三、把条件加进减仓规则，按年代和现用规则比较。
四、找一套在 9 个市场平均都好用的均线规则，并用“留一个市场不参与挑选”检验。
信号隔一天执行，单边成本 0.07%。经济数据按公布后才能看到计算。六种状态的历史收益写入 docs/data/regime.json 给网页用。
"""
import itertools
import json
import warnings

import numpy as np
import pandas as pd

import allocation as al
import regime
from buypoints import qqq, spy, tencent
from data import HERE
from oil import fred

warnings.filterwarnings("ignore")
COST = 0.0007
DECADES = [("1990", "2000"), ("2000", "2011"), ("2011", "2030")]


def markets():
    """{名称: (价格, 分段, 每年天数)}"""
    index = lambda code, first: tencent(code, first, dividends=False)
    return {
        "纳指综合": (fred("NASDAQCOM"), ["1973", "1990"], 252), "纳指 100": (qqq(), ["1990", "2000", "2011", "2030"], 252), "标普 500": (spy(), ["1990", "2000", "2011", "2030"], 252),
        "日经 225": (fred("NIKKEI225"), ["1952", "1970", "1990", "2010", "2030"], 252), "恒生": (index("hkHSI", 1990), ["1992", "2005", "2030"], 252), "国企指数": (index("hkHSCEI", 1993), ["1997", "2010", "2030"], 252),
        "上证": (index("sh000001", 1991), ["1995", "2010", "2030"], 252), "沪深 300": (index("sh000300", 2005), ["2008", "2030"], 252), "比特币": (fred("CBBTCUSD"), ["2017", "2030"], 365),
    }


def line(x, year=252):
    e = (1 + x).cumprod()
    return e.iloc[-1] ** (year / len(x)) - 1, (e / e.cummax() - 1).min(), x.mean() / x.std() * year ** 0.5


def text(m):
    return f"{m[0]:6.1%}/{m[1]:4.0%}/{m[2]:5.2f}"


def leave(r, flag):
    """flag 成立时空仓后的收益，现金不计利息。"""
    out = flag.astype(float).shift(2).fillna(0)
    return r * (1 - out) - out.diff().abs().fillna(0) * COST


def abroad(found):
    print("## 一、换市场：年化/回撤/夏普。中等 = 波动排在历史 58%～91%，极端 = 高于 91%（和 VIX 20、30 的位置相当）")
    table, rebound = [], []
    for name, (p, cuts, year) in found.items():
        r, weak = p.pct_change().fillna(0), p < p.rolling(200).mean()
        place = r.rolling(21).std().expanding(500).rank(pct=True)
        middle, extreme = (place > 0.58) & (place <= 0.91), place > 0.91
        after = (p.shift(-64) / p.shift(-1) - 1)
        for a, b in zip(cuts, cuts[1:]):
            x = [line(z[a:b], year) for z in (r, leave(r, weak), leave(r, weak & middle))]
            calm, panic = (after[a:b][weak[a:b] & z[a:b]].mean() for z in (middle, extreme))
            table.append([m[2] for m in x])
            rebound.append(panic > calm)
            print(f"  {name} {a}–{b}：持有 {text(x[0])}｜跌破 200 日线空仓 {text(x[1])}｜弱且中等空仓 {text(x[2])}｜弱市之后 3 个月：中等 {calm:+.1%} 极端 {panic:+.1%}")
    t = np.array(table)
    print(f"  {len(t)} 段里，夏普高于持有：200 日线 {np.sum(t[:, 1] > t[:, 0])} 段，弱且中等 {np.sum(t[:, 2] > t[:, 0])} 段；平均夏普 {t.mean(0).round(2).tolist()}；极端波动后反弹更强的 {sum(rebound)} 段")


def known(series, days, lag=1):
    """每个交易日收盘时已经公布的最新数值；lag 是从数据日期到公布隔几天。"""
    x, when = series.copy(), pd.to_datetime(days)
    x.index = pd.to_datetime(x.index) + pd.Timedelta(days=lag)
    x = x[~x.index.duplicated(keep="last")]
    return pd.Series(x.reindex(x.index.union(when)).ffill().reindex(when).values, days)


def conditions(q, s, vix):
    days, line200 = q.index, q.rolling(200).mean()
    credit, curve, policy, ten = (known(fred(x), days) for x in ("BAA10Y", "T10Y3M", "DFF", "DGS10"))
    claims = fred("ICSA").rolling(4).mean()
    jobs, oil = known(claims / claims.rolling(52).mean(), days, 6), known(fred("DCOILWTICO").clip(lower=5), days)
    month, weak = pd.to_datetime(days).month, q < line200
    out = {
        "VIX 在 20～30": (vix > 20) & (vix <= 30), "VIX 高于 30": vix > 30, "VIX 在近一年最高的两成": vix.rolling(252).rank(pct=True) > 0.8, "VIX 比 10 天前高": vix > vix.shift(10),
        "信用利差 3 个月扩大 0.25 点": credit - credit.shift(63) > 0.25, "信用利差高于一年均值": credit > credit.rolling(252).mean(),
        "收益率曲线倒挂": curve < 0, "一年内倒挂过、现已转正": (curve > 0) & ((curve < 0).rolling(252, min_periods=1).max() > 0),
        "半年加息 0.5 点以上": policy - policy.shift(126) > 0.5, "半年降息 0.5 点以上": policy - policy.shift(126) < -0.5, "10 年利率 3 个月升 0.5 点": ten - ten.shift(63) > 0.5,
        "申领失业金人数比一年均值高 5%": jobs > 1.05, "200 日线在下行": line200 < line200.shift(20), "低于 200 日线 5% 以上": q < line200 * 0.95, "跌破 200 日线不到 20 天": weak & ~(weak.rolling(20).min() > 0),
        "一年涨幅为负": q < q.shift(252), "QQQ 3 个月跑输 SPY": q / q.shift(63) < s / s.shift(63), "SPY 也在 200 日线下": s < s.rolling(200).mean(),
        "油价一年涨 50% 以上": oil / oil.shift(252) > 1.5, "5～10 月": pd.Series((month >= 5) & (month <= 10), days),
    }
    return {k: v.fillna(False) for k, v in out.items()}


def effects(q, s, weak, found):
    print("\n## 二、条件成立减不成立，之后 3 个月平均收益差几个百分点：1990 年代 / 2000–2010 / 2011 至今")
    after = {"QQQ": q.shift(-64) / q.shift(-1) - 1, "SPY": s.shift(-64) / s.shift(-1) - 1}
    for name, flag in found.items():
        parts, signs = [], []
        for fund, state, title in (("QQQ", weak, "弱市 QQQ"), ("SPY", weak, "弱市 SPY"), ("QQQ", ~weak, "强市 QQQ")):
            row = []
            for a, b in DECADES:
                y, on, st = after[fund][a:b], flag[a:b], state[a:b]
                row.append((y[st & on].mean() - y[st & ~on].mean()) * 100)
            parts.append(title + " " + "/".join("–" if v != v else f"{v:+.0f}" for v in row))
            signs.append(row)
        steady = [v for row in signs[:2] for v in row]
        mark = "  ★ 弱市里六段同向" if all(v > 0 for v in steady) or all(v < 0 for v in steady) else ""
        print(f"  {name}（{flag['1990':].mean():.0%} 时间，现在{'成立' if flag.iloc[-1] else '不成立'}）：{'｜'.join(parts)}{mark}")


def variants(q, s, vix, cash, weak, found):
    print("\n## 三、空仓规则按年代比较：年化/回撤/夏普（扣现金利率）")
    al.TABLES = al.tables()
    half = np.array([0, .5, 0, .5, 0, 0, 0, 0])[:, None]
    own = [regime.align(pd.Series(al.paths(t, half)[:, 0].astype(float), al.DAYS), q.index) for t in al.TABLES]
    middle, high = found["VIX 在 20～30"], found["VIX 在近一年最高的两成"]
    panic = (vix > 30) | high | found["信用利差 3 个月扩大 0.25 点"]
    rules = {
        "从不减仓": weak & False, "跌破 200 日线": weak, "现用：弱且 VIX 20～30": weak & middle, "弱且 VIX 不高于 30": weak & (vix <= 30), "弱且 VIX 不在近一年高位": weak & ~high, "弱且没有任何恐慌迹象": weak & ~panic,
        "现用，再要求 QQQ 跑输 SPY": weak & middle & found["QQQ 3 个月跑输 SPY"], "现用，再要求信用利差没扩大": weak & middle & ~found["信用利差 3 个月扩大 0.25 点"],
        "弱且利率急升": weak & found["10 年利率 3 个月升 0.5 点"], "弱且在 5～10 月": weak & found["5～10 月"], "现用，或者弱且利率急升": weak & (middle | found["10 年利率 3 个月升 0.5 点"]),
    }

    def result(r, flag, span=slice(None)):
        w = 1 - flag.astype(float).shift(2).fillna(0).reindex(r.index)
        c = cash.reindex(r.index)
        x = (w * r + (1 - w) * c - w.diff().abs().fillna(0) * COST)[span]
        m = line(x)
        return m[0], m[1], (x - c[span]).mean() / x.std() * 252 ** 0.5
    rq, rs = q.pct_change().fillna(0), s.pct_change().fillna(0)
    base = [result(r, rules["从不减仓"], slice(a, b)) for r in (rq, rs) for a, b in DECADES]
    for name, flag in rules.items():
        rows = [result(r, flag, slice(a, b)) for r in (rq, rs) for a, b in DECADES]
        mine = np.mean([result(x, flag) for x in own], axis=0)
        wins = sum(m[2] > n[2] for m, n in zip(rows, base))
        print(f"  {name}：QQQ {'｜'.join(text(m) for m in rows[:3])} ‖ SPY {'｜'.join(text(m) for m in rows[3:])} ‖ 求稳加追热 {text(mine)}　夏普 6 段胜 {wins}")


def universal(found):
    plans = list(itertools.product((100, 150, 200, 250), (0, 0.01, 0.02, 0.03, 0.05), (1, 5, 21), (None, 0.8, 0.9), (0, 0.5)))
    names, gains = [], []
    for name, (p, cuts, year) in found.items():
        r = p.pct_change().fillna(0)
        place = r.rolling(21).std().rolling(year).rank(pct=True)
        weights = {}
        for i, (n, band, every, panic, low) in enumerate(plans):
            average = p.rolling(n).mean()
            hold = pd.Series(np.where(p > average * (1 + band), 1.0, np.where(p < average * (1 - band), 0.0, np.nan)), p.index).ffill().fillna(1.0)
            if panic:
                hold = hold.where(~(place > panic), 1.0)
            if every > 1:
                keep = np.zeros(len(p), bool)
                keep[::every] = True
                hold = hold.where(keep).ffill().fillna(1.0)
            weights[i] = (low + (1 - low) * hold).shift(2).fillna(1.0)
        w = pd.DataFrame(weights)
        x = w.mul(r, axis=0) - w.diff().abs().fillna(0) * COST
        for a, b in zip(cuts, cuts[1:]):
            z, h = x[a:b], r[a:b]
            e, f, years = (1 + z).cumprod(), (1 + h).cumprod(), len(h) / year
            names.append(name)
            gains.append([z.mean() / z.std() * year ** 0.5 - h.mean() / h.std() * year ** 0.5, (e / e.cummax() - 1).min() - (f / f.cummax() - 1).min(), e.iloc[-1] ** (1 / years) - f.iloc[-1] ** (1 / years)])
    g, names = np.array(gains, float), np.array(names)
    average = lambda keep: np.mean([g[names == n].mean(0) for n in keep], axis=0)  # 每个市场权重相同
    title = lambda i: f"{plans[i][0]} 日线、缓冲 {plans[i][1]:.0%}、每 {plans[i][2]} 天看一次、{'不设恐慌例外' if not plans[i][3] else f'波动进近一年前 {1 - plans[i][3]:.0%} 不减'}、减到 {plans[i][4]:.0%}"
    m, every = average(found), list(found)
    print(f"\n## 四、{len(plans)} 种均线规则在 {len(every)} 个市场的平均改善（夏普、回撤、年化）")
    for i in np.argsort(-m[0])[:3]:
        print(f"  {title(i)}：{m[0, i]:+.2f}、{m[1, i] * 100:+.0f} 点、{m[2, i] * 100:+.1f} 点")
    left = []
    for name in every:
        i = int(np.argmax(average([n for n in every if n != name])[0]))
        left.append(g[names == name][:, :, i].mean(0))
        print(f"  不看{name}挑出的规则，用在{name}上：夏普 {left[-1][0]:+.2f}，回撤 {left[-1][1] * 100:+.0f} 点，年化 {left[-1][2] * 100:+.1f} 点")
    print("  平均：夏普 {:+.2f}，回撤 {:+.0f} 点，年化 {:+.1f} 点".format(*(np.mean(left, axis=0) * [1, 100, 100])))


def page(q, vix, weak):
    after = q.shift(-253) / q.shift(-1) - 1
    level = pd.Series(np.select([vix <= 20, vix <= 30], [0, 1], 2), q.index)
    cells = []
    for state in (False, True):
        for k in range(3):
            here = (weak == state) & (level == k) & vix.notna()
            y = lambda a, b: after[a:b][here[a:b]].dropna()
            cells.append({"weak": state, "fear": k, "share": round(float(here["1990":].mean()), 3), "all": round(float(y("1990", "2030").mean()), 3), "up": round(float((y("1990", "2030") > 0).mean()), 2),
                          "early": round(float(y("1990", "2011").mean()), 3), "late": round(float(y("2011", "2030").mean()), 3)})
    (HERE.parent / "docs" / "data" / "regime.json").write_text(json.dumps({"through": q.index[-1], "any": round(float(after["1990":].mean()), 3), "cells": cells}, ensure_ascii=False), "utf-8")


def main():
    q, s, vix, cash = regime.load()
    weak = q < q.rolling(200).mean()
    found, places = conditions(q, s, vix), markets()
    abroad(places)
    effects(q, s, weak, found)
    variants(q, s, vix, cash, weak, found)
    universal(places)
    page(q, vix, weak)


if __name__ == "__main__":
    main()
