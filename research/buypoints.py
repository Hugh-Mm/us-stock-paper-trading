"""QQQ 和 SPY 的买点：买点之后涨多少，以及拿现金等买点和有钱就买相比谁赚得多。用法：python research/buypoints.py

QQQ：2011 年前用纳指 100（不含股息，影响很小），之后用 QQQ；SPY：1993 年前用标普 500 加公开的股息率，之后用 SPY。都含股息。
现金按 3 个月美国国债计息。信号收盘后产生，下一个交易日收盘买入。
"""
import json
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from data import CACHE, URL, add_dividends
from oil import fred

warnings.filterwarnings("ignore")


def tencent(code, first, dividends=True):
    """腾讯日线的收盘净值（含股息，起点为 1），支持美股、港股和 A 股代码。早年的复权价会放大涨跌，所以股息要和原始价对照着找。指数没有股息。"""
    def yearly(kind):
        path = CACHE / "fred" / f"{code.replace('.', '_')}_{kind}.csv"
        if not path.exists():
            url = URL.replace("usfqkline", {"us": "usfqkline", "hk": "hkfqkline"}.get(code[:2], "fqkline"))

            def year(y):
                for attempt in range(5):
                    try:
                        with urllib.request.urlopen(f"{url}?param={code},day,{y}-01-01,{y}-12-31,320,{kind}", timeout=30) as r:
                            d = json.load(r)["data"]
                        d = d.get(code, {}) if isinstance(d, dict) else {}
                        return {x[0]: float(x[2]) for x in d.get(kind + "day") or d.get("day") or [] if x[0][:4] == str(y)}
                    except (OSError, ValueError):
                        time.sleep(1 + 2 * attempt)  # 请求太密时会暂时拒绝
                raise RuntimeError(f"下载失败：{code} {y}")
            with ThreadPoolExecutor(4) as pool:
                rows = {k: v for part in pool.map(year, range(first, 2027)) for k, v in part.items()}
            path.parent.mkdir(exist_ok=True)
            pd.Series(rows).sort_index().to_csv(path)
        return pd.read_csv(path, index_col=0).iloc[:, 0].rename("close").to_frame()
    raw = yearly("hfq")
    r = raw.close.pct_change()
    if dividends:
        adjusted = yearly("qfq").reindex(raw.index)
        r = add_dividends(r, adjusted.close.pct_change(fill_method=None), adjusted, raw)
    return (1 + r.fillna(0)).cumprod()


def chain(old, new):
    """用 new 的收益接在 old 后面。"""
    r = old.pct_change()
    fresh = new.pct_change().dropna()
    r = pd.concat([r[r.index < fresh.index[0]], fresh])
    return (1 + r.fillna(0)).cumprod()


def qqq():
    """2011 年前用不含股息的纳指 100（股息很少），之后用含股息的 QQQ。"""
    return chain(fred("NASDAQ100"), tencent("usQQQ.OQ", 2010))


def spy():
    """1993 年前用标普 500 加上当年公开的股息收益率，之后用含股息的 SPY。"""
    paid = {"1986": 0.0353, "1987": 0.0316, "1988": 0.0375, "1989": 0.0349, "1990": 0.0370, "1991": 0.0329, "1992": 0.0303}
    price = tencent("us.INX", 1986, dividends=False)
    r = price.pct_change().fillna(0) + pd.Series(price.index.str[:4], price.index).map(paid).fillna(0) / 252
    return chain((1 + r).cumprod(), tencent("usSPY.AM", 1993))


def signals(p, vix):
    ma, fast, change = p.rolling(200).mean(), p.rolling(50).mean(), p.diff()
    gain, loss = (x.ewm(alpha=1 / 14, min_periods=60).mean() for x in (change.clip(lower=0), -change.clip(upper=0)))
    rsi, off = 100 - 100 / (1 + gain / loss), p / p.rolling(252, min_periods=200).max() - 1
    v = vix.reindex(p.index).ffill(limit=3)
    crossed = lambda flag: flag & ~flag.shift(1, fill_value=True)
    return {
        "离一年高点跌 5%": off <= -0.05, "跌 10%": off <= -0.10, "跌 15%": off <= -0.15, "跌 20%": off <= -0.20, "跌 30%": off <= -0.30,
        "RSI 低于 30": rsi < 30, "单日跌 3% 以上": p.pct_change() <= -0.03, "恐慌指数 VIX 高于 30": v > 30, "VIX 高于 40": v > 40,
        "跌破 200 日线": crossed(p < ma), "站回 200 日线": crossed(p > ma), "低于 200 日线 10%": p < ma * 0.9, "50/200 日金叉": crossed(fast > ma),
        "200 日线上，跌 5%": (off <= -0.05) & (p > ma), "200 日线上，RSI 低于 40": (rsi < 40) & (p > ma), "创一年新高": off >= 0,
    }, {"离高点": off, "离 200 日线": p / ma - 1, "RSI": rsi, "VIX": v}


def spaced(flag, gap=21):
    out = []
    for i in np.flatnonzero(flag.fillna(False).values):
        if not out or i - out[-1] >= gap:
            out.append(int(i))
    return np.array(out, int)


def wealth(p, cash, flag, start, end):
    """每月存 1 份：攒着，信号出现后的下一个交易日全部买入。flag 为 None 表示有钱就买。返回期末金额。"""
    units, money, days = 0.0, 0.0, p.index
    for i in range(start, end):
        money *= cash[i]
        if days[i][:7] != days[i - 1][:7]:
            money += 1
        if money and (flag is None or flag[i - 1]):
            units, money = units + money / p.values[i], 0.0
    return units * p.values[end - 1] + money


def lump(p, cash, i, end, how, flag=None, limit=0):
    """i 日有 1 份现金。how：once 一次买；parts 分 limit 个月；wait 等信号，最多等 limit 天就买。返回 end 日的金额。"""
    grow = np.cumprod(cash[i:end + 1]) / cash[i]
    v = p.values
    if how == "once":
        return v[end] / v[i]
    if how == "parts":
        return np.mean([grow[k * 21] * v[end] / v[i + k * 21] for k in range(limit)])
    hit = np.flatnonzero(flag[i - 1:i - 1 + limit])
    k = int(hit[0]) if len(hit) else limit
    return grow[k] * v[end] / v[i + k]


def lumps(p, cash, flags, now, days):
    starts = np.arange(260, len(days) - 757, 5)
    off, line = now["离高点"].values, now["离 200 日线"].values
    like = (off[starts - 1] <= -0.05) & (off[starts - 1] >= -0.15) & (np.abs(line[starts - 1]) <= 0.03)
    f = lambda k: flags[k].fillna(False).values
    ways = {"一次买入": ("once",), "分 12 个月": ("parts", None, 12), "分 6 个月": ("parts", None, 6), "等跌 10%，最多一年": ("wait", f("跌 10%"), 252), "等跌 20%，最多两年": ("wait", f("跌 20%"), 504),
            "等 VIX 高于 30，最多一年": ("wait", f("恐慌指数 VIX 高于 30"), 252), "等站上 200 日线，最多一年": ("wait", (now["离 200 日线"] > 0).values, 252)}
    base = np.array([lump(p, cash, i, i + 756, "once") for i in starts])
    for name, way in ways.items():
        x = np.array([lump(p, cash, i, i + 756, *way) for i in starts])
        text = [f"3 年后中位 {np.median(x[m]) - 1:+.0%} 平均 {x[m].mean() - 1:+.0%} 最差一成 {np.quantile(x[m], 0.1) - 1:+.0%} 胜过一次买入 {np.mean(x[m] > base[m] + 1e-9):.0%}" for m in (np.ones(len(x), bool), like)]
        print(f"    {name}：{text[0]} || 和现在相似的时候：{text[1]}")
    years = sorted({days[i][:4] for i in starts[like]})
    print(f"    相似的日子 {like.sum()} 个，分布在 {len(years)} 个年份")


def main():
    funds = {"QQQ": qqq(), "SPY": spy()}
    days = funds["QQQ"].index.intersection(funds["SPY"].index)
    funds = {k: v.reindex(days) for k, v in funds.items()}
    vix, bill = fred("VIXCLS"), fred("DTB3").reindex(days).ffill() / 100
    cash = (1 + bill / 252).values
    print("## 直接持有")
    for a, b in (("1986", "2027"), ("1986", "2000"), ("2000", "2011"), ("2011", "2027")):
        text = []
        for k, p in funds.items():
            x = p[a:b]
            text.append(f"{k} 年化 {(x.iloc[-1] / x.iloc[0]) ** (252 / len(x)) - 1:.1%} 回撤 {(x / x.cummax() - 1).min():.0%}")
        print(f"  {a}–{b}：" + " | ".join(text))
    for y in (1, 5, 10):
        q, s = ((p.shift(-252 * y) / p).dropna() for p in funds.values())
        print(f"  任意一天买入拿 {y} 年：QQQ 胜过 SPY {np.mean(q > s):.0%}；亏钱 QQQ {np.mean(q < 1):.0%} SPY {np.mean(s < 1):.0%}；最差 QQQ {q.min() - 1:.0%} SPY {s.min() - 1:.0%}")
    rng = np.random.default_rng(1)
    first = 260
    for name, p in funds.items():
        flags, now = signals(p, vix)
        print(f"\n## {name} 现在（{days[-1]}）：" + " ".join(f"{k} {v.iloc[-1]:.0f}" if k in ("RSI", "VIX") else f"{k} {v.iloc[-1]:+.1%}" for k, v in now.items()) + " | 已触发：" + "、".join(k for k, f in flags.items() if f.iloc[-1]))
        ahead = {h: p.shift(-h - 1) / p.shift(-1) - 1 for h in (63, 252, 756)}
        everyday = {h: f.iloc[first:].dropna() for h, f in ahead.items()}
        print("  任何一天买：" + " ".join(f"{h} 天 {f.mean():+.1%} 涨 {np.mean(f > 0):.0%}" for h, f in everyday.items()))
        starts = [i for i in range(first, len(days) - 2520, 63)]
        full = wealth(p, cash, None, first, len(days))
        now10 = np.array([wealth(p, cash, None, i, i + 2520) for i in starts])
        for k, flag in flags.items():
            at = spaced(flag)
            at = at[at >= first]
            text = []
            for h, f in ahead.items():
                x = f.iloc[at].dropna()
                early, late = (x[(x.index < "2007")].mean() - everyday[h][everyday[h].index < "2007"].mean(), x[(x.index >= "2007")].mean() - everyday[h][everyday[h].index >= "2007"].mean())
                text.append(f"{h}天 {x.mean():+.0%} 涨{np.mean(x > 0):.0%}" + (f" 超额前{early:+.0%}后{late:+.0%} 运气{np.mean(rng.choice(everyday[h].values, (2000, len(x))).mean(1) >= x.mean()):.0%}" if h == 252 else ""))
            f = flag.fillna(False).values
            wait = np.array([wealth(p, cash, f, i, i + 2520) for i in starts]) / now10
            gaps = np.diff(np.r_[first, np.flatnonzero(f[first:]) + first, len(f)])
            print(f"  {k}（{len(at)} 次）：" + " | ".join(text) + f" || 等它再买：40 年终值 {wealth(p, cash, f, first, len(days)) / full - 1:+.0%}，10 年中位 {np.median(wait) - 1:+.1%}，赢 {np.mean(wait > 1):.0%}，最长等 {gaps.max() / 252:.1f} 年")
        print("  一整笔钱怎么买（拿满 3 年）：")
        lumps(p, cash, flags, now, days)


if __name__ == "__main__":
    main()
