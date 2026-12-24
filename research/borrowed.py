"""把 A 股选股和加密看板两个项目的规则搬到美股上检验。用法：python research/borrowed.py（先运行 indexes.py --download）

两部分：三条对比规则加上各种仓位、止损、止盈和过滤；六套 A 股买卖规则。收盘出信号，次日开盘成交，每边成本 0.07%，不收资金费。
成分股都用当时的名单。先看 2011–2018 年，再看 2019 年以后。
"""
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import data
import indexes
from data import CACHE, HERE
from signals import rsi

sys.path.insert(0, str(HERE.parent))
from trader import rules  # noqa: E402

COST, BORROW, OHLC = 0.0007, 0.04, CACHE / "ohlc.pkl"


def one(symbol):
    if not (CACHE / "hfq" / f"{symbol}_4.json").exists():
        return symbol, None
    part = data.clean(symbol, data.load("qfq", "SPY").index)
    if part is None:
        return symbol, None
    rows = [x for i in range(len(data.WINDOWS)) for x in json.loads((CACHE / "hfq" / f"{symbol}_{i}.json").read_text())]
    d = pd.DataFrame([(x[0], float(x[2]), float(x[3]), float(x[4])) for x in rows], columns=list("dchl")).drop_duplicates("d").set_index("d")
    part["up"], part["down"] = (d.h / d.c).clip(lower=1), (d.l / d.c).clip(upper=1)
    return symbol, part


def tables():
    if not OHLC.exists() and __name__ != "__main__":  # 导入时不能开多进程，否则会互相等待，所以另开一个程序生成
        subprocess.run([sys.executable, "-W", "ignore", __file__, "--tables"], check=True)
    if not OHLC.exists():
        with ProcessPoolExecutor(4) as pool:
            parts = {s: p for s, p in pool.map(one, sorted(indexes.LISTS["code"]), chunksize=8) if p}
        days = data.load("qfq", "SPY").index
        pd.to_pickle({k: pd.DataFrame({s: p[k] for s, p in parts.items()}).reindex(days).astype("float32")
                      for k in ("returns", "price", "intraday", "dollars", "up", "down")}, OHLC)
    return pd.read_pickle(OHLC)


T = tables()
if __name__ == "__main__" and "--tables" in sys.argv:
    sys.exit()
PRICE = T["price"].ffill(limit=3)
C = (1 + T["returns"].astype(float).fillna(0)).cumprod().where(PRICE.notna())
O, H, L = C / (1 + T["intraday"]), C * T["up"], C * T["down"]
O, H, L = O.where(T["price"].notna(), C), H.where(T["price"].notna(), C), L.where(T["price"].notna(), C)
DAYS, NAMES = C.index, list(C)
AT = {s: i for i, s in enumerate(NAMES)}
FIRST = int(np.searchsorted(DAYS, "2011-02"))
FUND = pd.read_pickle(CACHE / "clean.pkl")[0]["returns"].QQQ.reindex(DAYS).fillna(0)
QQQ = (1 + FUND).cumprod()
STRONG = (QQQ > QQQ.rolling(100).mean()).values
MEAN = lambda k: C.rolling(k).mean()
ATR = pd.DataFrame(np.fmax(H - L, np.fmax((H - C.shift()).abs(), (L - C.shift()).abs())), DAYS, NAMES).rolling(14, min_periods=10).mean()
RSI = rsi(C)
NDX, SPX = indexes.members("nasdaq100", DAYS), indexes.members("sp500", DAYS)
SECTOR = {r["Symbol"]: r["GICS Sector"] for r in json.loads((HERE / "gics.json").read_text())} if (HERE / "gics.json").exists() else {}
c, o, h, l, atr = (x.values.astype(float) for x in (C, O, H, L, ATR))
ENDS = [int(x[-1]) if len(x := np.flatnonzero(col)) else -1 for col in T["price"].notna().values.T]  # 每只股票最后一个有行情的日子


def cash_out(held, t):
    """被收购或退市的股票没有行情后，按最后价格换成现金，不再占着名额。返回收回的金额。"""
    gone = [held.pop(i) for i in list(held) if t > ENDS[i]]
    return sum(p["q"] * p["last"] for p in gone)


def inside(sets):
    m = np.zeros(C.shape, bool)
    for t, s in enumerate(sets):
        m[t, [AT[x] for x in s if x in AT]] = True
    return m & C.notna().values


def sector_strong(share):
    move, out = C / C.shift(20) - 1, pd.DataFrame(True, DAYS, NAMES)
    groups = {g: [s for s in NAMES if SECTOR.get(s) == g] for g in set(SECTOR.values())}
    rank = pd.DataFrame({g: move[m].mean(axis=1) for g, m in groups.items() if m}).rank(axis=1, pct=True)
    for g, m in groups.items():
        for s in m:
            out[s] = rank[g] > 1 - share
    return out.values


MONTHLY = [k for k in rules.RULES if k not in rules.YEARLY]


def picks(when):
    """每个调仓日三条按月换股的规则的前 30 名。"""
    found, rules.TOP, rules.KEEP = {}, 30, {}
    for t in when:
        live = [s for s in NDX[t] if s in AT and not np.isnan(c[t, AT[s]])]
        table = rules.facts({s: [x for x in c[max(0, t - 259):t + 1, AT[s]] if x == x] for s in live})
        found[t] = {k: [AT[s] for s in rules.choose(k, table)] for k in MONTHLY}
    return found


def simulate(orders, slots=10, sell_missing=None, stop=None, trail=False, half=False, target=None, target_atr=None, days=None, loser=None,
             cut=None, risk=None, heat=None, cap=1.0, gate=None, leave=None):
    """orders[t]：t 日收盘后的候选（按优先顺序）。sell_missing：候选日里排在这个名次以外的持仓卖掉。返回 (净值, 平均仓位, 笔数)。"""
    cash, held, curve, used, count = 1.0, {}, [], [], 0
    for t in range(FIRST, len(DAYS)):
        y = t - 1
        ranked = orders.get(y)
        cash += cash_out(held, t)
        open_gate = gate is None or gate[y]
        for i, p in list(held.items()):
            gone = p["sell"] or (ranked is not None and sell_missing and i not in ranked[:sell_missing]) or (gate is not None and leave is None and not open_gate and ranked is not None)
            if gone and o[t, i] == o[t, i]:
                cash += p["q"] * o[t, i] * (1 - COST)
                del held[i]
        total = cash + sum(p["q"] * (c[y, i] if c[y, i] == c[y, i] else p["last"]) for i, p in held.items())
        if ranked is not None and open_gate:
            for i in ranked:
                if len(held) >= slots:
                    break
                if i in held or not o[t, i] == o[t, i] or not atr[y, i] > 0:
                    continue
                gap = (stop or 2.0) * atr[y, i]
                size = total / slots * cap if risk is None else total * risk / (gap / o[t, i])
                if heat and sum(0 if p["half"] else p["q"] * (p["in"] - p["stop"]) for p in held.values()) + size * gap / o[t, i] > heat * total + 1e-12:
                    break
                size = min(size, max(0.0, cash + (cap - 1) * total))
                if size < total * 0.002:
                    break
                cash -= size
                held[i] = {"q": size * (1 - COST) / o[t, i], "in": o[t, i], "gap": gap, "stop": o[t, i] - gap if stop else -1.0, "half": False, "day": t,
                           "sell": False, "last": o[t, i], "atr": atr[y, i], "cut": False}
                count += 1
        for i, p in list(held.items()):
            if not l[t, i] == l[t, i]:
                continue
            if l[t, i] <= p["stop"]:
                cash += p["q"] * min(o[t, i], p["stop"]) * (1 - COST)
                del held[i]
                continue
            goal = p["in"] * (1 + target) if target else p["in"] + target_atr * p["atr"] if target_atr else None
            if goal and h[t, i] >= goal:
                cash += p["q"] * max(o[t, i], goal) * (1 - COST)
                del held[i]
                continue
            if half and not p["half"] and h[t, i] >= p["in"] + 2 * p["gap"]:
                cash += p["q"] / 2 * max(o[t, i], p["in"] + 2 * p["gap"]) * (1 - COST)
                p["q"], p["half"], p["stop"] = p["q"] / 2, True, p["in"]
            if trail:
                p["stop"] = max(p["stop"], h[t, i] - p["gap"])
            p["last"], age = c[t, i], t - p["day"] + 1
            p["sell"] = bool((days and age >= days) or (loser and age >= loser and c[t, i] < p["in"] and not p["half"]) or (leave is not None and leave[t, i])
                             or (cut and age >= cut[1] and not p["half"]))
            if cut and age == cut[0] and not p["half"] and not p["cut"]:
                cash += p["q"] / 2 * c[t, i] * (1 - COST)
                p["q"], p["cut"] = p["q"] / 2, True
        value = sum(p["q"] * p["last"] for p in held.values())
        cash -= max(0.0, -cash) * BORROW / 252
        curve.append(max(cash + value, 1e-9))
        used.append(value / curve[-1])
    return pd.Series(curve, DAYS[FIRST:]), float(np.mean(used)), count


def stats(x):
    d = x.pct_change().dropna()
    f = lambda z: float(z.mean() / z.std() * 252 ** 0.5) if z.std() > 0 else 0.0
    return [float(x.iloc[-1] ** (252 / len(d)) - 1), float((x / x.cummax() - 1).min()), f(d), f(d[d.index < "2019"]), f(d[d.index >= "2019"])]


OVERLAYS = {
    "原规则": {}, "2 ATR 止损": {"stop": 2}, "3 ATR 止损": {"stop": 3}, "3 ATR 移动止损": {"stop": 3, "trail": True},
    "2 ATR 止损 + 2R 平一半": {"stop": 2, "half": True}, "涨 20% 卖": {"target": 0.2}, "涨 25% 卖": {"target": 0.25},
    "满 10 天还亏就卖": {"loser": 10}, "7 天平一半、14 天全平": {"stop": 2, "half": True, "cut": (7, 14)},
    "每笔风险 1%，2 ATR，2R 平一半": {"stop": 2, "half": True, "risk": 0.01, "heat": 0.08}, "五仓，每笔 1.5%": {"stop": 2, "half": True, "risk": 0.015, "heat": 0.08, "slots": 5},
    "每笔 1.5%，最多 2 倍": {"stop": 2, "half": True, "risk": 0.015, "heat": 0.08, "cap": 2.0}, "只买前 5 名": {"slots": 5}, "跌出前 20 名才卖": {"sell_missing": 20},
    "弱市不开仓": {"gate": "strong"}, "只买价格高于 EMA50": {"need": "ema"}, "只买 20 日线高于 60 日线": {"need": "ma"}, "只买 RSI 高于 50": {"need": "rsi"},
    "只买强势行业（前 50%）": {"need": "sector"}, "每周调仓": {"weekly": True}, "至少两条规则同时选中": {"need": "vote"},
}


def overlay(job):
    rule, name = job
    option = dict(OVERLAYS[name])
    days = pd.to_datetime(DAYS)
    turn = (lambda t: days[t].weekday() < days[t - 1].weekday()) if option.pop("weekly", False) else (lambda t: DAYS[t][:7] != DAYS[t - 1][:7])
    found = picks([t - 1 for t in range(FIRST, len(DAYS)) if turn(t)])
    need = option.pop("need", None)
    ok = {"ema": lambda: (C > C.ewm(span=50, min_periods=50).mean()).values, "ma": lambda: (MEAN(20) > MEAN(60)).values, "rsi": lambda: (RSI > 50).values,
          "sector": lambda: sector_strong(0.5)}.get(need, lambda: None)()
    orders = {}
    for t, by in found.items():
        chosen = by[rule]
        if ok is not None:
            chosen = [i for i in chosen if ok[t, i]]
        if need == "vote":
            chosen = [i for i in chosen if sum(i in by[k][:20] for k in by) >= 2]
        orders[t] = chosen
    if option.pop("gate", None):
        option["gate"] = STRONG
    slots = option.pop("slots", 10)
    curve, used, count = simulate(orders, slots=slots, sell_missing=option.pop("sell_missing", slots), **option)
    return rule, name, stats(curve), used, count


def events():
    """六套 A 股规则：{名称: (每日候选, 参数)}。股票池为当时的标普 500 加纳指 100。"""
    ok = inside([a | b for a, b in zip(SPX, NDX)])
    v = T["dollars"].astype(float)
    ratio, quiet = v / v.rolling(5).mean().shift(), (v.rolling(5).mean() < v.rolling(20).mean()).shift(fill_value=False)
    ma5, ma10, ma20, ma250 = MEAN(5), MEAN(10), MEAN(20), MEAN(250)
    week = pd.Series(pd.to_datetime(DAYS).to_period("W").astype(str), DAYS)
    wc = C.ffill().groupby(week.values).last()
    spread = lambda x: pd.DataFrame(x.shift().reindex(week.values).values, DAYS, NAMES)
    up = spread(((wc > wc.rolling(10).mean()) & (wc.rolling(10).mean() > wc.rolling(10).mean().shift())).astype(float)) == 1
    hot = spread(rsi(wc)) >= 70
    fast = C.ewm(span=12, min_periods=60).mean() - C.ewm(span=26, min_periods=60).mean()
    column = fast - fast.ewm(span=9, min_periods=9).mean()
    dead = (column < 0) & (column.shift() >= 0)
    low5 = RSI.rolling(5).min()
    vol = T["returns"].astype(float).rolling(120, min_periods=100).std()
    calm = vol.where(ok).rank(axis=1, pct=True)
    a = up & (L <= ma20).rolling(5).max().eq(1) & (low5 >= 35) & (low5 <= 55) & quiet & (C > H.shift()) & (C > ma5) & (ratio > 1.2)
    diverge = (L.rolling(5).min() < L.rolling(25).min().shift(5)) & (low5 > RSI.rolling(25).min().shift(5))
    b = (ma250 >= ma250.shift(20)) & ((low5 < 30) | diverge) & (column < 0) & (column > column.shift()) & (column.shift() <= column.shift(2)) & (C > O) & (C > C.shift())
    top, bottom = H.rolling(20).max().shift(), L.rolling(20).min().shift()
    x = up & (top / bottom - 1 <= 0.15) & (C > top) & (ratio > 1.5) & (RSI >= 50) & (RSI <= 70)
    still = (calm <= 0.1) & up & (L <= ma10).rolling(5).max().eq(1) & quiet & (C > ma5) & (C.shift() <= ma5.shift()) & (ratio > 1.2)
    sector = sector_strong(0.5)
    order = lambda flag, key: {t: sorted(np.flatnonzero(flag[t]), key=lambda i: key[t, i]) for t in np.flatnonzero(flag.any(axis=1))}
    liquid = -v.fillna(0).values
    trend_exit, bounce_exit = (dead | hot).values, (RSI >= 60).values
    paper = dict(slots=5, target=0.2, days=60)
    out = {}
    for name, flag in (("A 趋势回调", a), ("C 放量突破", x)):
        f = flag.values & ok
        out[f"{name}，原卖法"] = (order(f, liquid), dict(slots=5, stop=3, trail=True, leave=trend_exit, days=60))
        out[f"{name}，涨 20% 或 60 天"] = (order(f, liquid), paper)
        g = f & STRONG[:, None] & (sector if name[0] == "A" else True)
        out[f"{name}，加大盘强势" + ("和强势行业" if name[0] == "A" else "")] = (order(g, liquid), paper)
    f = b.values & ok
    out["B 超跌反弹，原卖法"] = (order(f, liquid), dict(slots=5, stop=1.5, target_atr=2, leave=bounce_exit, days=5))
    out["B 超跌反弹，涨 20% 或 60 天"] = (order(f, liquid), paper)
    out["B 超跌反弹，加大盘强势和强势行业"] = (order(f & STRONG[:, None] & sector, liquid), paper)
    out["静水回踩（低波动代替低换手低估值）"] = (order(still.values & ok, vol.values), dict(slots=5, target=0.25, days=60))
    move = T["returns"].astype(float).where(ok).mean(axis=1).fillna(0)
    drop = (1 + move).rolling(5).apply(np.prod, raw=True).values - 1
    fell = ((C / C.shift(20) - 1).rank(axis=1) + (C / C.shift(60) - 1).rank(axis=1)).where(ok).values
    for limit in (0.05, 0.07):
        out[f"独立思考：5 日跌 {limit:.0%} 买跌得最多的 5 只"] = ({t: [i for i in np.argsort(fell[t]) if fell[t, i] == fell[t, i]][:5] for t in np.flatnonzero(drop <= -limit)}, dict(slots=5, days=10))
    friday = [t for n, t in enumerate(t for t in range(FIRST - 1, len(DAYS) - 1) if week.iloc[t] != week.iloc[t + 1]) if n % 4 == 0]
    out["压舱石（低波动代替低换手）3 只"] = ({t: [i for i in np.argsort(np.where(ok[t], vol.values[t], np.nan)) if ok[t, i] and vol.values[t, i] > 0][:9] for t in friday}, dict(slots=3, sell_missing=9))
    return out


def main():
    show = lambda s, u, n: f"年化 {s[0]:6.1%} 回撤 {s[1]:6.1%} 夏普 {s[2]:5.2f}（前 {s[3]:5.2f} 后 {s[4]:5.2f}） 仓位 {u:.0%} {n} 笔"
    print("QQQ", show(stats(QQQ.iloc[FIRST:] / QQQ.iloc[FIRST]), 1, 1))
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(overlay, [(k, n) for k in MONTHLY for n in OVERLAYS]))
    for rule in MONTHLY:
        rows = [x[1:] for x in done if x[0] == rule]
        base = rows[0][1]
        print(f"\n## {rules.RULES[rule][0]}")
        for name, s, u, n in rows:
            mark = "  ★" if s[3] > base[3] and s[4] > base[4] else ""
            print(f"  {name:<22} {show(s, u, n)}{mark}")
    print("\n## A 股规则")
    for name, (orders, option) in events().items():
        print(f"  {name:<26} {show(*(lambda r: (stats(r[0]), r[1], r[2]))(simulate(orders, **option)))}")


if __name__ == "__main__":
    main()
