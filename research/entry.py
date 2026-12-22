"""开仓规则对比：都用 6 个月动量排名，只改变开仓、调仓和止损方式。用法：python research/entry.py"""
import numpy as np
import pandas as pd

from factors import CALENDAR, ELIGIBLE, INDEX, MONTH_STARTS, POOLS, PRICE, RETURNS, STOCKS

LIVE = ["AAPL", "NVDA", "TSLA", "MSFT", "GOOGL", "SPY", "QQQ"]
COST, FUNDING = 0.0007, 0.04
COLUMN = {s: i for i, s in enumerate(RETURNS)}
R = RETURNS.fillna(0).values
MOMENTUM = (INDEX / INDEX.shift(126) - 1).values
ABOVE_200 = (INDEX / INDEX.rolling(200).mean() - 1).values > 0
VOLATILITY = RETURNS.rolling(63, min_periods=50).std().values
LISTED = PRICE.notna().rolling(253).sum() >= 250
LIQUID = LISTED.copy()
LIQUID[STOCKS] = ELIGIBLE
DAYS = [(pd.Timestamp(b) - pd.Timestamp(a)).days for a, b in zip(CALENDAR, CALENDAR[1:])]
WEEK_STARTS = [i for i in range(MONTH_STARTS[0], len(CALENDAR))
               if pd.Timestamp(CALENDAR[i]).weekday() < pd.Timestamp(CALENDAR[i - 1]).weekday()]
SCHEDULE = {"month": MONTH_STARTS, "week": WEEK_STARTS, "quarter": MONTH_STARTS[::3]}


def choose(rule, day, columns, allowed, top):
    """返回目标权重，只使用 day 收盘及以前的数据。"""
    weights = np.zeros(len(columns))
    known = allowed & ~np.isnan(MOMENTUM[day, columns])
    if rule == "hold":
        weights[known] = 1 / max(1, known.sum())
        return weights
    score = np.where(known, MOMENTUM[day, columns], -9)
    picks = np.argsort(-score)[:top]
    picks = picks[score[picks] > -9]
    if rule in ("rising", "volatility"):
        picks = picks[score[picks] > 0]
    elif rule == "above200":
        picks = picks[ABOVE_200[day, columns][picks]]
    elif rule == "market" and not ABOVE_200[day, COLUMN["SPY"]]:
        picks = picks[:0]
    weights[picks] = 1 / top
    if rule == "volatility" and len(picks):
        inverse = 1 / VOLATILITY[day, columns][picks]
        weights[picks] = inverse / inverse.sum() * len(picks) / top
    return weights


def simulate(pool, top, rule="rising", schedule="month", steps=1, stop=None, trailing=False):
    columns = np.array([COLUMN[s] for s in pool])
    allowed = (LISTED if pool is LIVE else LIQUID)[pool].values
    points, n = set(SCHEDULE[schedule]), len(columns)
    weights, target, price, reference = np.zeros(n), np.zeros(n), np.ones(n), np.ones(n)
    equity, left, turnover, curve = 1.0, 0, 0.0, []
    for t in range(MONTH_STARTS[0], len(CALENDAR) - 1):
        new = None
        if t in points:
            target, left = choose(rule, t - 1, columns, allowed[t - 1], top), steps
        if left:
            new, left = weights + (target - weights) / left, left - 1
        if stop and t not in points:
            hit = (price / reference < 1 - stop) & (weights > 0)
            if hit.any():
                new = np.where(hit, 0, weights if new is None else new)
                target = np.where(hit, 0, target)
        if new is not None:
            traded = np.abs(new - weights).sum()
            turnover += traded
            equity *= 1 - COST * traded
            opened = (weights == 0) & (new > 0)
            price[opened] = reference[opened] = 1
            weights = new
        move = R[t + 1, columns]
        gain = (weights * move).sum() - weights.sum() * FUNDING * DAYS[t] / 365
        weights = weights * (1 + move) / (1 + gain)
        equity *= 1 + gain
        price = price * (1 + move)
        if trailing:
            reference = np.maximum(reference, price)
        curve.append(equity)
    curve = pd.Series(curve, index=CALENDAR[MONTH_STARTS[0] + 1:])
    daily = curve.pct_change().dropna()
    annual = lambda c: (c.iloc[-1] / c.iloc[0]) ** (252 / (len(c) - 1)) - 1
    return {"annual": annual(curve), "drawdown": (curve / curve.cummax() - 1).min(),
            "sharpe": daily.mean() / daily.std() * 252 ** 0.5, "early": annual(curve[curve.index < "2019"]),
            "late": annual(curve[curve.index >= "2018-12-31"]), "turnover": turnover / len(curve) * 252}


RULES = [("等权持有（对照）", {"rule": "hold"}), ("选前几名，不加条件", {"rule": "top"}), ("只买上涨的（现用）", {}),
         ("只买高于 200 日线的", {"rule": "above200"}), ("SPY 高于 200 日线才开仓", {"rule": "market"}),
         ("每周调仓", {"schedule": "week"}), ("每季调仓", {"schedule": "quarter"}), ("分 5 天建仓", {"steps": 5}),
         ("按波动率分配仓位", {"rule": "volatility"}), ("加 10% 止损", {"stop": 0.1}),
         ("加 20% 移动止损", {"stop": 0.2, "trailing": True})]

if __name__ == "__main__":
    for title, pool, top in (("现用的 7 只", LIVE, 3), ("2011 大盘股", POOLS["large_2011"], 10), ("OKX 美股", POOLS["okx"], 10)):
        print(f"\n## {title}，持有前 {top} 只")
        for name, options in RULES:
            r = simulate(pool, top, **options)
            print(f"{name:<16} 年化 {r['annual']:6.1%} 回撤 {r['drawdown']:6.1%} 夏普 {r['sharpe']:.2f}"
                  f" | 前段 {r['early']:6.1%} 后段 {r['late']:6.1%} | 年换手 {r['turnover']:.1f}")
