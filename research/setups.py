"""三套买点的回测。用法：python research/setups.py（先运行 data.py）

收盘出信号，次日开盘买入。超额 = 该股票 − 同一股票池同期等权平均；t 值按月平均后计算，避免同一天扎堆的信号被重复计数。
"""
import json

import numpy as np
import pandas as pd

from data import CACHE, WINDOWS
from signals import rsi

COST, FUNDING, FIRST_DAY, SPLIT = 0.0007, 0.04, "2011-02", "2019"
NAMES = {"pullback": "回踩 20 日线", "reversal": "超跌反转", "breakout": "箱体突破"}


def bars(tables, names):
    """用复权收盘价还原开高低，成交额代替成交量，拆股日不会失真。"""
    close = (1 + tables["returns"][names].fillna(0)).cumprod().where(tables["price"][names].notna())
    high, low = {}, {}
    for s in names:
        rows = [x for i in range(len(WINDOWS)) for x in json.loads((CACHE / "hfq" / f"{s}_{i}.json").read_text())]
        d = pd.DataFrame([(x[0], float(x[2]), float(x[3]), float(x[4])) for x in rows], columns=["d", "c", "h", "l"])
        d = d.drop_duplicates("d").set_index("d").reindex(close.index)
        high[s], low[s] = (d.h / d.c).clip(lower=1), (d.l / d.c).clip(upper=1)
    open_ = close / (1 + tables["intraday"][names])
    return open_, close * pd.DataFrame(high), close * pd.DataFrame(low), close, tables["dollars"][names]


def weekly_up(close):
    """只用已经走完的周：周收盘高于 10 周均线，且 10 周均线高于前一周。"""
    week = pd.Series(pd.to_datetime(close.index).to_period("W").astype(str), close.index)
    last = close.ffill().groupby(week.values).last()
    mean = last.rolling(10).mean()
    done = ((last > mean) & (mean > mean.shift())).shift().reindex(week.values)
    done.index = close.index
    return done.fillna(False).astype(bool)


def setups(open_, high, low, close, volume):
    mean = lambda k: close.rolling(k).mean()
    ma5, ma20, ma250, strength = mean(5), mean(20), mean(250), rsi(close)
    ratio = volume / volume.rolling(5).mean().shift()
    quiet = (volume.rolling(5).mean() < volume.rolling(20).mean()).shift(fill_value=False)
    lowest = strength.rolling(5).min()
    pullback = ((low <= ma20).rolling(5).max().eq(1) & (lowest >= 35) & (lowest <= 55) & quiet
                & (close > high.shift()) & (close > ma5) & (ratio > 1.2))

    fast = close.ewm(span=12, min_periods=60).mean() - close.ewm(span=26, min_periods=60).mean()
    column = fast - fast.ewm(span=9, min_periods=9).mean()
    # 底背离：近 5 日价格创之前 25 日新低，RSI 的低点却更高
    divergence = (low.rolling(5).min() < low.rolling(25).min().shift(5)) & (lowest > strength.rolling(25).min().shift(5))
    reversal = ((ma250 >= ma250.shift(20)) & ((lowest < 30) | divergence) & (column < 0) & (column > column.shift())
                & (column.shift() <= column.shift(2)) & (close > open_) & (close > close.shift()))

    top, bottom = high.rolling(20).max().shift(), low.rolling(20).min().shift()
    breakout = (weekly_up(close) & (top / bottom - 1 <= 0.15) & (close > top) & (ratio > 1.5)
                & (strength >= 50) & (strength <= 70))
    return {"pullback": pullback, "reversal": reversal, "breakout": breakout}


def prepare():
    tables, pools = pd.read_pickle(CACHE / "clean.pkl")
    names = [s for s in tables["returns"] if s not in ("SPY", "QQQ")]
    price, dollars = tables["price"][names], tables["dollars"][names]
    eligible = (price.notna().rolling(253).sum() >= 250) & (price >= 5) & (dollars.rolling(60).median() >= 2e7)
    data = bars(tables, names)
    return data, {k: v & eligible for k, v in setups(*data).items()}, eligible, pools


def study(flag, pool, data, eligible, hold):
    """返回每次信号的 (日期, 收益, 超额)，已扣一买一卖成本。"""
    open_, close = data[0][pool], data[3][pool].ffill()
    gain = close.shift(-hold) / open_.shift(-1) - 1
    average = gain.where(eligible[pool]).mean(axis=1)
    hit = gain.where(flag[pool])[gain.index >= FIRST_DAY].stack().dropna()
    days = hit.index.get_level_values(0)
    return pd.DataFrame({"day": days, "gain": hit.values - 2 * COST, "excess": hit.values - 2 * COST - average.reindex(days).values})


def t_value(events):
    monthly = events.groupby(events.day.str[:7]).excess.mean()
    return monthly.mean() / monthly.std() * len(monthly) ** 0.5 if len(monthly) > 10 else np.nan


def portfolio(flag, pool, data, exit_rule, slots=10):
    """最多同时持有 10 只，每只 10%；信号多于空位时先选成交额大的。返回 (净值, 平均仓位, 交易次数)。"""
    open_, high, low, close, volume = (x[pool].values for x in data)
    filled, mean20 = data[3][pool].ffill().values, data[3][pool].rolling(20).mean().values
    before = np.vstack([np.full(len(pool), np.nan), close[:-1]])
    atr = pd.DataFrame(np.fmax(high - low, np.fmax(abs(high - before), abs(low - before)))).rolling(14, min_periods=10).mean().values
    signal, days = flag[pool].values, data[3].index
    start = int(np.searchsorted(days, FIRST_DAY))
    cash, held, curve, used, trades = 1.0, {}, [], [], []
    for t in range(start, len(days)):
        for s in list(held):  # 前一日收盘决定的卖出，今天开盘执行
            p = held[s]
            if p["sell"] and not np.isnan(open_[t, s]):
                cash += p["qty"] * open_[t, s] * (1 - COST)
                trades.append(open_[t, s] / p["cost"] - 1 - 2 * COST)
                del held[s]
        total = cash + sum(p["qty"] * filled[t - 1, s] for s, p in held.items())
        for s in sorted(np.flatnonzero(signal[t - 1]), key=lambda s: -volume[t - 1, s]):
            if len(held) < slots and s not in held and not np.isnan(open_[t, s]):
                size = min(total / slots, cash)
                cash -= size
                held[s] = {"qty": size * (1 - COST) / open_[t, s], "cost": open_[t, s], "stop": open_[t, s] - 2 * atr[t - 1, s],
                           "day": t, "sell": False}
        for s, p in list(held.items()):
            if exit_rule != "hold" and low[t, s] <= p["stop"]:  # 跳空低开按开盘价
                price = min(open_[t, s], p["stop"]) if t > p["day"] else p["stop"]
                cash += p["qty"] * price * (1 - COST)
                trades.append(price / p["cost"] - 1 - 2 * COST)
                del held[s]
            elif t - p["day"] >= 19 or exit_rule == "trend" and close[t, s] < mean20[t, s]:
                p["sell"] = exit_rule != "trend" or close[t, s] < mean20[t, s]
        value = sum(p["qty"] * filled[t, s] for s, p in held.items())
        cash -= value * FUNDING / 252
        curve.append(cash + value)
        used.append(value / (cash + value))
    return pd.Series(curve, days[start:]), np.mean(used), np.array(trades)


def measure(c):
    d = c.pct_change().dropna()
    annual = lambda x: (x.iloc[-1] / x.iloc[0]) ** (252 / (len(x) - 1)) - 1
    return annual(c), (c / c.cummax() - 1).min(), d.mean() / d.std() * 252 ** 0.5, annual(c[c.index < SPLIT]), annual(c[c.index >= "2018-12-31"])


def main():
    data, flags, eligible, pools = prepare()
    for title, pool in pools.items():
        print(f"\n## {title}")
        for key, name in NAMES.items():
            for hold in (5, 10, 20, 60):
                e = study(flags[key], pool, data, eligible, hold)
                a, b = e[e.day < SPLIT], e[e.day >= SPLIT]
                print(f"  {name} 持有 {hold:>2} 天：{len(e):>5} 次 平均 {e.gain.mean():+.2%} 上涨 {(e.gain > 0).mean():.0%}"
                      f" 超额 {e.excess.mean():+.2%} t {t_value(e):+.2f} | 前 {a.excess.mean():+.2%} (t {t_value(a):+.1f}) 后 {b.excess.mean():+.2%} (t {t_value(b):+.1f})")
        any_ = flags["pullback"] | flags["reversal"] | flags["breakout"]
        for key, flag in [*flags.items(), ("any", any_)]:
            for rule, text in (("hold", "持有 20 天"), ("stop", "20 天 + 2ATR 止损"), ("trend", "跌破 20 日线或 2ATR 止损")):
                c, used, trades = portfolio(flag, pool, data, rule)
                m = measure(c)
                print(f"  组合 {NAMES.get(key, '三套合用')} {text}：年化 {m[0]:5.1%} 回撤 {m[1]:6.1%} 夏普 {m[2]:.2f} 前 {m[3]:5.1%} 后 {m[4]:5.1%}"
                      f" | 仓位 {used:.0%} {len(trades)} 笔 胜率 {(trades > 0).mean():.0%} 盈亏比 {trades[trades > 0].mean() / -trades[trades <= 0].mean():.2f}")
    last = data[3].index[-1]
    print("\n最近 10 个交易日的信号")
    for key, name in NAMES.items():
        f = flags[key][pools["okx"]].iloc[-10:]
        print(f"  {name}", {d: [s for s in f if f.at[d, s]] for d in f.index if f.loc[d].any()}, "最后一天", last)


if __name__ == "__main__":
    main()
