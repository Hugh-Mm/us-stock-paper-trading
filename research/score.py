"""按评分做多做空的回测。用法：python research/score.py（先运行 data.py）

收盘打分，下一交易日收盘成交。两种用法：
- 按排名：每隔几天买入最高分的 10%、卖空最低分的 10%。起始日不同结果会不同，取 5 种起始日的平均。
- 按分数线：达到 +40 开多、−40 开空，分数回到 0 才平仓。
"""
import json

import numpy as np
import pandas as pd

from data import CACHE, HERE
from signals import POINTS, SCORES, components, total

COST, FUNDING, HOLD = 0.0007, 0.04, 20
TABLES, POOLS = pd.read_pickle(CACHE / "clean.pkl")
NAMES = [s for s in TABLES["returns"] if s not in ("SPY", "QQQ")]
R, PRICE, DOLLARS = (TABLES[k][NAMES] for k in ("returns", "price", "dollars"))
DAYS = R.index
CLOSE = (1 + R.fillna(0)).cumprod().where(PRICE.notna())
ELIGIBLE = (PRICE.notna().rolling(253).sum() >= 250) & (PRICE >= 5) & (DOLLARS.rolling(60).median() >= 2e7)
PARTS = components(CLOSE, (1 + R) / (1 + TABLES["intraday"][NAMES]) - 1, DOLLARS, ELIGIBLE)
FIRST = int(np.searchsorted(DAYS, "2011-02"))
GROWTH = (1 + R.fillna(0)).cumprod()
GAPS = np.diff(pd.to_datetime(DAYS).values).astype("timedelta64[D]").astype(int)


def forward(pool, h=HOLD):
    """t+1 收盘买入、持有 h 天的收益，减去同池当时可交易股票的平均。"""
    f = (GROWTH[pool].shift(-1 - h) / GROWTH[pool].shift(-1) - 1).where(ELIGIBLE[pool])
    return f.sub(f.mean(axis=1), axis=0)


def learned(pool):
    """每年初用此前全部数据做岭回归，得出各项权重，再缩放到满分 100。前 3 年只用来学习。"""
    ahead, keys = forward(pool), list(POINTS)
    score, history = pd.DataFrame(np.nan, DAYS, pool), {}
    for year in range(2014, int(DAYS[-1][:4]) + 1):
        stop = int(np.searchsorted(DAYS, f"{year}-01-01")) - HOLD - 2  # 收益必须在年初前已经实现
        rows = slice(FIRST, stop, 5)
        y = ahead.iloc[rows].clip(-0.5, 0.5).values.ravel()
        x = np.column_stack([PARTS[k][pool].iloc[rows].values.ravel() for k in keys]).astype(float)
        ok = ~np.isnan(y)
        x, y = x[ok], y[ok]
        w = np.linalg.solve(x.T @ x + 0.02 * len(x) * np.eye(len(keys)), x.T @ y)
        w *= 100 / np.abs(w).sum()
        history[year] = dict(zip(keys, w.round(1)))
        days = (DAYS >= f"{year}-01-01") & (DAYS < f"{year + 1}-01-01")
        score.loc[days] = total({k: PARTS[k][pool][days] for k in keys}, history[year])
    return score, history


def simulate(score, pool, sides="多空", every=20, share=0.1, line=None, cost=COST, funding=FUNDING, start=FIRST):
    """每个方向最多 100% 仓位、等权。按分数线时至少分 10 份，信号少就留现金。返回 (净值, 年换手)。"""
    s, ok = score[pool].values, (ELIGIBLE[pool] & score[pool].notna()).values
    r, size = R[pool].fillna(0).values, len(pool)
    curves, turnover = [], 0.0
    for offset in (range(0, every, every // 5) if line is None else [0]):
        weights, side, daily = np.zeros(size), np.zeros(size), []
        for t in range(start, len(DAYS) - 1):
            target = None
            if line is None and (t - start) % every == offset:
                live = np.flatnonzero(ok[t - 1])
                order = live[np.argsort(s[t - 1][live], kind="stable")]
                n = max(3, round(len(live) * share))
                target = np.zeros(size)
                if "多" in sides:
                    target[order[::-1][:n]] += 1 / n
                if "空" in sides:
                    target[order[:n]] -= 1 / n
            elif line is not None:
                x, new = np.where(ok[t - 1], s[t - 1], 0), side.copy()
                new[(side > 0) & (x < 0) | (side < 0) & (x > 0)] = 0
                if "多" in sides:
                    new[x >= line] = 1
                if "空" in sides:
                    new[x <= -line] = -1
                if (new != side).any():
                    side = new
                    target = side / max(10, (side > 0).sum(), (side < 0).sum())
            paid = 0.0
            if target is not None:
                traded = np.abs(target - weights).sum()
                paid, weights, turnover = cost * traded, target, turnover + traded
            gain = (weights * r[t + 1]).sum() - weights[weights > 0].sum() * funding * GAPS[t] / 365 - paid
            daily.append(max(gain, -1.0))
            weights = weights * (1 + r[t + 1]) / max(1 + gain, 1e-9)
        curves.append(np.cumprod(1 + np.array(daily)))
    return pd.Series(np.mean(curves, axis=0), DAYS[start + 1:]), turnover / len(curves) / len(daily) * 252


def hold(pool, start=FIRST):
    r = R[pool].where(ELIGIBLE[pool].shift(1, fill_value=False)).mean(axis=1).fillna(0) - FUNDING / 252
    return (1 + r.iloc[start + 1:]).cumprod(), 0.0


def measure(curve):
    def part(c):
        d = c.pct_change().dropna()
        return [(c.iloc[-1] / c.iloc[0]) ** (252 / len(d)) - 1, (c / c.cummax() - 1).min(), d.mean() / d.std() * 252 ** 0.5]
    whole, early, late = part(curve), part(curve[curve.index < "2019"]), part(curve[curve.index >= "2018-12-31"])
    return [round(float(x), 4) for x in (*whole, early[0], late[0])]


def buckets(score, pool):
    f, s = forward(pool).iloc[FIRST:], score[pool].iloc[FIRST:].where(ELIGIBLE[pool])
    rows, edges = [], [-101, -50, -30, -10, 10, 30, 50, 101]
    for a, b in zip(edges, edges[1:]):
        inside = f.where((s > a) & (s <= b))
        rows.append([max(a, -100), min(b, 100), int(inside.notna().sum().sum()),
                     *(round(float(inside[half].stack().mean()), 4) for half in (f.index < "2019", f.index >= "2019"))])
    return rows


def main():
    plain, begin, out = total(PARTS)[NAMES], int(np.searchsorted(DAYS, "2014-01-02")), {}
    for title, pool in POOLS.items():
        fitted, history = learned(pool)
        cases = [("等权持有（对照）", hold(pool)), ("排名前 10% 做多、后 10% 做空", simulate(plain, pool)),
                 ("只做多排名前 10%", simulate(plain, pool, "多")), ("只做空排名后 10%", simulate(plain, pool, "空"))]
        for line in (30, 40, 50):
            cases += [(f"±{line} 分开仓，回到 0 分平仓", simulate(plain, pool, line=line)),
                      (f"只做多：+{line} 分开仓，回到 0 分平仓", simulate(plain, pool, "多", line=line))]
        later = [("等权持有（对照）", hold(pool, begin)), ("数据定权重，多空", simulate(fitted, pool, start=begin)),
                 ("数据定权重，只做多", simulate(fitted, pool, "多", start=begin)), ("常识权重，只做多", simulate(plain, pool, "多", start=begin))]
        free = simulate(plain, pool, every=5, cost=0, funding=0)[0].pct_change().dropna()
        table = lambda rows: [[name, *measure(curve), round(turnover, 1)] for name, (curve, turnover) in rows]
        out[title] = {"buckets": buckets(plain, pool), "rules": table(cases), "learned": table(later),
                      "t": round(float(free.mean() / free.std() * len(free) ** 0.5), 2)}
        print(f"\n## {title}  多空组合不计成本的 t 值 {out[title]['t']}")
        for row in out[title]["buckets"]:
            print(f"  {row[0]:>4}～{row[1]:<4} {row[2]:>7} 次  前段 {row[3]:6.2%}  后段 {row[4]:6.2%}")
        for name, annual, drop, sharpe, early, late, turnover in out[title]["rules"] + [["2014 起：" + r[0], *r[1:]] for r in out[title]["learned"]]:
            print(f"  {name:<24} 年化 {annual:6.1%} 回撤 {drop:6.1%} 夏普 {sharpe:5.2f} | 前段 {early:6.1%} 后段 {late:6.1%} | 换手 {turnover}")
        print("  数据权重", {y: {k: float(v) for k, v in history[y].items()} for y in (2014, 2020, 2026)})
    path = HERE.parent / "docs" / "data" / "score.json"
    path.write_text(json.dumps({"through": DAYS[-1], "scores": SCORES, "pools": out}, ensure_ascii=False, separators=(",", ":")), "utf-8")


if __name__ == "__main__":
    main()
