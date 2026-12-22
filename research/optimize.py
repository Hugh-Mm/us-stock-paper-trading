"""现用动量规则能怎么改进。用法：python research/optimize.py（先运行 data.py）

只用 2011–2018 年挑选改法，再用 2019 年以后验收。每次只改一处，和现用规则比较。
"""
import numpy as np
import pandas as pd

from macro import COST, DAYS, FIRST, FUNDING, GAPS, LIVE, R, SPLIT, TABLES
from score import ELIGIBLE, POOLS
from signals import SECTOR_OF

BASE = {"looks": (126,), "buffer": 0, "weight": "equal", "target": None, "cap": 1.0, "weeks": False, "sector": None, "hedge": 0.0,
        "funding": FUNDING, "cost": COST, "leverage": 1.0}


class Pool:
    def __init__(self, names, top):
        self.names, self.top = names, top
        price = TABLES["price"][names]
        self.r = R[names].fillna(0).values
        index = (1 + R[names].fillna(0)).cumprod().where(price.notna())
        self.past = {k: (index / index.shift(k) - 1).values for k in (63, 126, 189, 252)}
        self.ok = ((price.notna().rolling(253).sum() >= 250) if names is LIVE else ELIGIBLE[names]).values
        self.vol = R[names].rolling(63, min_periods=40).std().values * 252 ** 0.5
        self.sector = [SECTOR_OF.get(s, s) for s in names]

    def pick(self, t, held, p):
        """t 日收盘后的目标权重，合计不超过 1。"""
        known = self.ok[t] & ~np.isnan(self.past[126][t])
        if len(p["looks"]) == 1:
            score = np.where(known, self.past[p["looks"][0]][t], np.nan)
        else:  # 多个周期取平均名次
            score = np.nanmean([pd.Series(np.where(known, self.past[k][t], np.nan)).rank(pct=True).values for k in p["looks"]], axis=0)
        if p["weight"] == "risk_rank":
            score = score / self.vol[t]
        good = known & (self.past[126][t] > 0) & ~np.isnan(score)
        order = [i for i in np.argsort(-np.where(good, score, -1e9)) if good[i]]
        chosen, count = [], {}
        stay = [i for i in order[:self.top + p["buffer"]] if held[i] > 0]
        for i in stay + [i for i in order if i not in stay]:
            if len(chosen) == self.top:
                break
            if p["sector"] and count.get(self.sector[i], 0) >= p["sector"]:
                continue
            chosen.append(i)
            count[self.sector[i]] = count.get(self.sector[i], 0) + 1
        w = np.zeros(len(self.names))
        if chosen:
            w[chosen] = 1 / self.top
            if p["weight"] == "inverse":
                inverse = 1 / self.vol[t][chosen]
                w[chosen] = inverse / inverse.sum() * len(chosen) / self.top
        return w

    def run(self, **change):
        p = {**BASE, **change}
        n = len(self.names)
        w, base, sleeves, equity, exposure, scale, used = np.zeros(n), np.zeros(n), [np.zeros(n)] * 4, 1.0, [], p["leverage"], []
        week = 0
        for t in range(FIRST, len(DAYS) - 1):
            monthly = DAYS[t][:7] != DAYS[t - 1][:7]
            weekly = pd_weekday[t] < pd_weekday[t - 1]
            trade = False
            if p["weeks"] and weekly:
                week += 1
                sleeves[week % 4] = self.pick(t - 1, sleeves[week % 4], p)
                base, trade = sum(sleeves) / 4, True
            elif not p["weeks"] and monthly:
                base, trade = self.pick(t - 1, base, p), True
            if p["target"] and (weekly or trade) and base.any():
                recent = self.r[t - 63:t] @ base
                want = min(p["cap"], p["target"] / max(recent.std() * 252 ** 0.5, 0.01))
                if trade or abs(want / scale - 1) > 0.15:
                    scale, trade = want, True
            paid = 0.0
            if trade:
                goal = base * scale
                paid, w = p["cost"] * np.abs(goal - w).sum(), goal
            gain = w @ self.r[t + 1] - w.sum() * p["funding"] * GAPS[t] / 365 - paid
            equity *= max(1 + gain, 0)
            exposure.append(equity)
            used.append(w.sum())
            w = w * (1 + self.r[t + 1]) / max(1 + gain, 1e-9)
        return pd.Series(exposure, DAYS[FIRST + 1:]), float(np.mean(used))


pd_weekday = pd.to_datetime(DAYS).weekday.values


def stats(c):
    d = c.pct_change().dropna()
    return (c.iloc[-1] / c.iloc[0]) ** (252 / len(d)) - 1, (c / c.cummax() - 1).min(), d.mean() / d.std() * 252 ** 0.5


VARIANTS = {
    "现用规则": {}, "3、6、12 个月平均名次": {"looks": (63, 126, 252)}, "缓冲：掉出前几名一半以外才卖": {"buffer": "half"},
    "分四批，每周换四分之一": {"weeks": True}, "按波动率分配仓位": {"weight": "inverse"}, "按涨幅 ÷ 波动率排名": {"weight": "risk_rank"},
    "控制波动：目标 20%": {"target": 0.20}, "控制波动：目标 15%": {"target": 0.15}, "每个板块最多两只": {"sector": 2},
    "改用挂单（单边 0.02%）": {"cost": 0.0002}, "改用现货代币（无资金费，单边 0.12%）": {"funding": 0.0, "cost": 0.0012},
}


def main():
    pools = {"现用 7 只": Pool(LIVE, 3), "OKX 美股": Pool(POOLS["okx"], 10), "2011 大盘股": Pool(POOLS["large_2011"], 10)}
    table = {}
    for name, change in VARIANTS.items():
        row = []
        for pool in pools.values():
            c = dict(change)
            if c.get("buffer") == "half":
                c["buffer"] = max(1, pool.top // 2)
            curve, used = pool.run(**c)
            early, late = curve[curve.index < SPLIT], curve[curve.index >= "2018-12-31"]
            row.append((stats(early), stats(late), stats(curve), used))
        table[name] = row
    print("每格：年化 / 回撤 / 夏普")
    f = lambda s: f"{s[0]:6.1%}/{s[1]:6.1%}/{s[2]:.2f}"
    for name, row in table.items():
        gain = [np.mean([r[k][2] - b[k][2] for r, b in zip(row, table["现用规则"])]) for k in (0, 1)]
        print(f"{name:<20} 夏普变化 挑选期 {gain[0]:+.2f} 验收期 {gain[1]:+.2f} | " + " | ".join(f"{p}: 前 {f(r[0])} 后 {f(r[1])}" for p, r in zip(pools, row)))
    return pools


if __name__ == "__main__":
    main()
