"""给四条规则加时间刹车、止盈和行业上限。用法：python research/brakes.py（先运行 borrowed.py 生成行情缓存）

时间刹车：每满 W 周检查一次，这段时间涨幅不到 g 就卖，20 个交易日内不再买回，空位次日由排名靠前的补上。
行业上限：同一大类最多 3 只。行业代码来自 SEC（industry.json，现在的分类；已退市的 40 只按公开资料手工补）。
收盘出信号，次日开盘成交，单边成本 0.07%，不收资金费，现金不计利息。先看 2011–2018 年，再看 2019 年以后。
"""
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

import borrowed as b
from data import HERE

warnings.filterwarnings("ignore")
RULES = {"strong": "追强", "steady": "求稳", "dip": "买回调", "hot": "追热"}
OK, DAYS, c, o, h = b.inside(b.NDX), b.DAYS, b.C.ffill(limit=3).values, b.o, b.h
SIC = json.loads((HERE / "industry.json").read_text())
MONTH = {t for t in range(b.FIRST, len(DAYS)) if DAYS[t][:7] != DAYS[t - 1][:7]}
WEEKS, GAINS = (4, 6, 8, 12), (0.0, 0.05, 0.10)


def broad(code):
    """芯片、存储、芯片设备、电脑和通信硬件算同一大类；软件和互联网、制药和生物技术、媒体和电信各算一类。"""
    if code[:3] in ("355", "357", "366", "367", "382"):
        return "芯片硬件"
    return {"737": "软件互联网", "283": "制药生物"}.get(code[:3]) or ("媒体电信" if code[:2] in ("48", "78", "79") else code[:2])


GROUP = {"broad": [broad(SIC.get(s, s)) for s in b.NAMES], "fine": [SIC.get(s, s)[:3] for s in b.NAMES]}


@lru_cache(None)
def ranking(rule):
    """每天收盘后的排名，前 60 只。"""
    past = pd.DataFrame(c).pipe(lambda x: x / x.shift(126) - 1).values
    calm = -pd.DataFrame(c).pct_change(fill_method=None).rolling(126, min_periods=120).std().values
    money = b.T["dollars"].astype(float).rolling(21, min_periods=15).mean().values
    pct = lambda x: pd.DataFrame(np.where(OK, x, np.nan)).rank(axis=1, pct=True).values
    lead = pct(past)
    score = {"strong": past, "steady": lead + pct(calm), "dip": np.where(lead > 0.7, -b.RSI.values, np.nan), "hot": money}[rule]
    score = np.where(OK & np.isfinite(c) & ((past > 0) | (rule == "hot")), score, np.nan)
    out = {}
    for t in range(b.FIRST - 1, len(DAYS)):
        found = np.flatnonzero(np.isfinite(score[t]))
        out[t] = found[np.argsort(-score[t, found], kind="stable")][:60].tolist()
    return out


def simulate(rule, slots=10, keep=None, review="month", target=None, days=None, need=None, cap=None, shift=0, most=3, start=0):
    """keep：调仓日排名在这个名次以内就继续拿。review：month、year、每几个交易日，或 None（不按排名调仓，空位每天补）。most：每类上限；start：推迟几天开始。"""
    ranks, group = ranking(rule), GROUP.get(cap)
    keep = keep or (20 if rule == "dip" else slots)
    if review == "month":
        when = {t + shift for t in MONTH}
    elif review == "year":
        when = {t + shift for t in MONTH if DAYS[t][5:7] == "01"}
    else:
        when = set(range(b.FIRST + shift, len(DAYS), review)) if review else set()
    cash, held, banned, curve, count = 1.0, {}, {}, [], 0

    def fits(chosen, i):
        return group is None or sum(group[j] == group[i] for j in chosen) < most

    for t in range(b.FIRST + start, len(DAYS)):
        y, price = t - 1, o[t]
        cash += b.cash_out(held, t)
        for i in [i for i, p in held.items() if p["sell"] and price[i] == price[i]]:
            cash += held.pop(i)["q"] * price[i] * (1 - b.COST)
        value = lambda i: held[i]["q"] * (price[i] if price[i] == price[i] else held[i]["last"])
        ranked = [i for i in ranks[y] if price[i] == price[i] and banned.get(i, 0) <= t]
        if t in when:
            chosen = []
            for i in [i for i in ranked[:keep] if i in held] + [i for i in ranked if i not in held]:
                if len(chosen) < slots and fits(chosen, i):
                    chosen.append(i)
            total = cash + sum(value(i) for i in held)
            want = {i: total / slots * (1 - 2 * b.COST) for i in chosen}
            for i in list(held):
                if i not in want and price[i] == price[i]:
                    cash += held.pop(i)["q"] * price[i] * (1 - b.COST)
            for i in sorted(want, key=lambda i: want[i] - (value(i) if i in held else 0)):
                delta = want[i] - (value(i) if i in held else 0)
                delta = min(delta, max(0.0, cash / (1 + b.COST)))
                cash -= delta + abs(delta) * b.COST
                if i in held:
                    held[i]["q"] += delta / price[i]
                elif delta > 0:
                    held[i] = {"q": delta / price[i], "in": price[i], "mark": price[i], "day": t, "sell": False, "last": price[i]}
                    count += 1
        elif len(held) < slots:
            total = cash + sum(value(i) for i in held)
            for i in ranked[:30]:
                size = min(total / slots, cash / (1 + b.COST))
                if len(held) >= slots or size < total * 0.01:
                    break
                if i not in held and fits(held, i):
                    cash -= size * (1 + b.COST)
                    held[i] = {"q": size / price[i], "in": price[i], "mark": price[i], "day": t, "sell": False, "last": price[i]}
                    count += 1
        for i, p in list(held.items()):
            if c[t, i] != c[t, i]:
                continue
            if target and h[t, i] >= p["in"] * (1 + target):
                cash += p["q"] * max(price[i] if price[i] == price[i] else 0, p["in"] * (1 + target)) * (1 - b.COST)
                banned[i] = t + 20
                del held[i]
                continue
            p["last"], age = c[t, i], t - p["day"] + 1
            if days and age >= days:
                p["sell"] = True
            if need and age % (need[0] * 5) == 0:
                if c[t, i] < p["mark"] * (1 + need[1]):
                    p["sell"], banned[i] = True, t + 21
                p["mark"] = c[t, i]
        curve.append(cash + sum(p["q"] * p["last"] for p in held.values()))
    return pd.Series(curve, DAYS[b.FIRST + start:]), count


PLANS = {"原规则": {}, "涨 25% 或 60 天": dict(review=None, target=0.25, days=60), "涨 20% 或 60 天": dict(review=None, target=0.20, days=60), "拿满 10 天": dict(review=None, days=10),
         "每 4 周看，跌出前 30 才卖": dict(review=20, keep=30), "5 只，每 4 周看，跌出前 15 才卖": dict(review=20, slots=5, keep=15), "3 只，每 4 周看，跌出前 9 才卖": dict(review=20, slots=3, keep=9)}
PLANS |= {f"{w} 周涨不到 {g:.0%} 就卖，仍按月调仓": dict(need=(w, g)) for w in WEEKS for g in GAINS}
PLANS |= {f"{w} 周涨不到 {g:.0%} 就卖，否则一直拿": dict(need=(w, g), review=None) for w in WEEKS for g in GAINS}
CAPS = {None: "", "broad": " + 每大类最多 3 只"}


def one(job):
    rule, name, cap, shift = job
    curve, count = simulate(rule, cap=cap, shift=shift, **PLANS[name])
    return job, b.stats(curve), count, curve


def check(job):
    """同一做法换 8 个起点（不按月调仓时推迟开始，按月时推迟调仓日），返回平均结果。"""
    rule, option = job
    key = "start" if option.get("review", "month") is None else "shift"
    runs = [b.stats(simulate(rule, **option, **{key: k})[0]) for k in ((0, 7, 14, 21, 28, 35, 42, 49) if key == "start" else (0, 2, 4, 6, 8, 11, 14, 17))]
    return np.mean(runs, axis=0), np.min([x[2] for x in runs]), np.max([x[2] for x in runs])


def second(done):
    """第二步：看第一步的发现是不是碰巧。"""
    base = {r: done[(r, "原规则", None, 0)][0] for r in RULES}
    print("\n## 时间刹车的规律：四条规则平均，夏普变化 / 回撤变化")
    for tail in ("仍按月调仓", "否则一直拿"):
        for w in WEEKS:
            text = []
            for g in GAINS:
                x = [done[(r, f"{w} 周涨不到 {g:.0%} 就卖，{tail}", None, 0)][0] for r in RULES]
                text.append(f"要求 {g:.0%}：{np.mean([a[2] - base[r][2] for a, r in zip(x, RULES)]):+.2f} / {np.mean([a[1] - base[r][1] for a, r in zip(x, RULES)]) * 100:+.0f}")
            print(f"  {w} 周，{tail}  " + "  ".join(text))
    tests = [(r, o) for r in RULES for o in (
        {}, *(dict(cap="broad", most=m) for m in (2, 3, 4, 5)), *(dict(need=(w, 0.0)) for w in (10, 12, 14, 16)), *(dict(need=(w, 0.0), cap="broad") for w in (10, 12, 14, 16)),
        *(dict(need=(w, 0.0), review=None, cap="broad") for w in (10, 12, 14, 16)))]
    with ProcessPoolExecutor(4) as pool:
        out = list(pool.map(check, tests, chunksize=2))
        listed = list(PLANS)[:7]
        fixed = list(pool.map(check, [(r, PLANS[n]) for r in RULES for n in listed], chunksize=2))
    print("\n## 列出的卖法，四条规则、8 个起点平均")
    for k, n in enumerate(listed):
        m = np.mean([fixed[i * len(listed) + k][0] for i in range(len(RULES))], axis=0)
        print(f"  {n}：年化 {m[0]:.1%} 回撤 {m[1]:.0%} 夏普 {m[2]:.2f}")
    print("\n## 换 8 个起点的平均结果")
    for (r, o), (m, low, high) in zip(tests, out):
        name = "、".join([*(["原规则"] if not o else []), *([f"每大类最多 {o.get('most', 3)} 只"] if o.get("cap") else []), *([f"{o['need'][0]} 周不涨就卖{'，不按月调仓' if 'review' in o else ''}"] if "need" in o else [])])
        print(f"  {RULES[r]} {name}：年化 {m[0]:.1%} 回撤 {m[1]:.0%} 夏普 {m[2]:.2f}（前 {m[3]:.2f} 后 {m[4]:.2f}） 范围 {low:.2f}～{high:.2f}")


def daily(job):
    rule, cap, shift = job
    return job, simulate(rule, cap=cap, shift=shift)[0].pct_change().fillna(0)


def third():
    """几份钱各按自己的规则买卖，每月恢复等分；每种都取 8 个调仓日的平均。"""
    shifts = (0, 2, 4, 6, 8, 11, 14, 17)
    with ProcessPoolExecutor(4) as pool:
        r = dict(pool.map(daily, [(k, cap, n) for k in RULES for cap in (None, "broad") for n in shifts], chunksize=4))
    drop = lambda x, a, z: float(((1 + x[a:z]).cumprod() / (1 + x[a:z]).cumprod().cummax() - 1).min())
    print("\n## 行业上限在不同时期的最大回撤（8 个调仓日平均）：不限 → 每大类最多 3 只")
    for k in RULES:
        text = [f"{a[:4]}–{z[:4]} {np.mean([drop(r[(k, None, n)], a, z) for n in shifts]):.0%} → {np.mean([drop(r[(k, 'broad', n)], a, z) for n in shifts]):.0%}" for a, z in (("2011", "2015"), ("2015", "2019"), ("2019", "2022"), ("2022", "2026"), ("2026", "2027"))]
        print(f"  {RULES[k]}：" + "，".join(text))
    month = lambda x: pd.Series(x.index.str[:7], x.index)
    print("\n## 组合")
    for keys in (("strong", "hot"), ("strong", "steady"), ("steady", "hot"), ("strong", "steady", "hot"), tuple(RULES)):
        for cap in (None, "broad"):
            found = []
            for n in shifts:
                x = pd.DataFrame({k: r[(k, cap, n)] for k in keys})
                grow = (1 + x).groupby(month(x)).cumprod().mean(axis=1)
                before = grow.groupby(month(x)).shift(1).fillna(1)
                found.append(b.stats((grow / before).cumprod()))
            m = np.mean(found, axis=0)
            print(f"  {'+'.join(RULES[k] for k in keys)}{CAPS[cap]}：年化 {m[0]:.1%} 回撤 {m[1]:.0%} 夏普 {m[2]:.2f}（前 {m[3]:.2f} 后 {m[4]:.2f}）")


def main():
    q = b.stats(b.QQQ.iloc[b.FIRST:] / b.QQQ.iloc[b.FIRST])
    show = lambda s: f"年化 {s[0]:5.1%} 回撤 {s[1]:4.0%} 夏普 {s[2]:.2f}（前 {s[3]:.2f} 后 {s[4]:.2f}）"
    print("QQQ", show(q))
    jobs = [(r, n, k, 0) for r in RULES for n in PLANS for k in CAPS] + [(r, "原规则", "fine", 0) for r in RULES]
    with ProcessPoolExecutor(4) as pool:
        done = {j: (s, n, x) for j, s, n, x in pool.map(one, jobs, chunksize=4)}
        better = {r: [j for j in jobs if j[0] == r and done[j][0][3] > done[(r, "原规则", None, 0)][0][3] and done[j][0][4] > done[(r, "原规则", None, 0)][0][4]] for r in RULES}
        first = {r: max((j for j in jobs if j[0] == r), key=lambda j: done[j][0][3]) for r in RULES}
        look = sorted({*sum(better.values(), []), *first.values(), *[(r, "原规则", None, 0) for r in RULES]}, key=str)
        moved = {j: [] for j in look}
        for j, s, _, _ in pool.map(one, [(*j[:3], k) for j in look for k in (4, 8, 12, 16)], chunksize=4):
            moved[(*j[:3], 0)].append(s)
    label = lambda j: j[1] + ("" if j[2] is None else " + 每大类最多 3 只" if j[2] == "broad" else " + 每细分行业最多 3 只")
    for r, name in RULES.items():
        print(f"\n## {name}：{sum(j[0] == r for j in jobs)} 种里 {len(better[r])} 种前后两段都比原规则好")
        fixed = [(r, n, k, 0) for n in list(PLANS)[:7] for k in CAPS] + [(r, "原规则", "fine", 0)]
        for j in fixed:
            print(f"  {label(j):<34}{show(done[j][0])} {done[j][1]} 笔")
        brake = [j for j in jobs if j[0] == r and j[1] in list(PLANS)[7:]]
        print(f"  时间刹车 {len(brake)} 种：夏普中位 {np.median([done[j][0][2] for j in brake]):.2f}，回撤中位 {np.median([done[j][0][1] for j in brake]):.0%}，年化中位 {np.median([done[j][0][0] for j in brake]):.1%}")
        for title, group in (("按 2011–2018 选出的第一名", [first[r]]), ("两段都更好的", sorted(better[r], key=lambda j: -min(done[j][0][3:]))[:5]), ("原规则换调仓日", [(r, "原规则", None, 0)])):
            for j in group:
                m = moved[j]
                print(f"  ▶ {title}：{label(j)} {show(done[j][0])} | 换 4 个调仓日 年化 {np.mean([s[0] for s in m]):.1%} 夏普 {np.mean([s[2] for s in m]):.2f} 回撤 {np.mean([s[1] for s in m]):.0%}")
    second(done)
    third()
    pd.to_pickle({j: x[2] for j, x in done.items()}, b.CACHE / "brakes.pkl")


if __name__ == "__main__":
    main()
