"""四条规则在历史纳指 100 成分股里的回测，写入 docs/data/rules.json。用法：python research/rules.py（先运行 indexes.py --download）"""
import json
import sys

import numpy as np
import pandas as pd

import indexes
from data import CACHE, HERE

sys.path.insert(0, str(HERE.parent))
from trader import rules  # noqa: E402

COST = 0.0007
MONTHLY = [k for k in rules.RULES if k not in rules.YEARLY]


def run(r, p, funding=0.0):
    """返回 {规则: 净值}、等权净值、{规则: 每月持仓}。按现货计算，不收资金费。"""
    p = p.ffill(limit=3)
    level = (1 + r.fillna(0)).cumprod().where(p.notna())
    days, names, moves = r.index, list(r), r.fillna(0).values
    inside, column = indexes.members("nasdaq100", days), {s: i for i, s in enumerate(names)}
    gaps = np.diff(pd.to_datetime(days).values).astype("timedelta64[D]").astype(int)
    first, values = int(np.searchsorted(days, "2011-02")), level.values
    books = {k: np.zeros(len(names)) for k in [*MONTHLY, *rules.VARIANTS, "equal"]}
    curves, held = {k: [1.0] for k in books}, {k: {} for k in books if k != "equal"}
    for t in range(first, len(days) - 1):
        paid = dict.fromkeys(books, 0.0)
        if days[t][:7] != days[t - 1][:7]:
            live = [s for s in inside[t - 1] if s in column and not np.isnan(values[t - 1, column[s]]) and not np.isnan(values[t, column[s]])]
            closes = {s: [x for x in values[max(0, t - 260):t, column[s]] if x == x] for s in live}
            table = rules.facts(closes)
            for k in books:
                rule, size = rules.VARIANTS.get(k, (k, rules.TOP))[:2]
                chosen = live if k == "equal" else rules.choose(rule, table, {names[i] for i in np.flatnonzero(books[k])}, size)
                target = np.zeros(len(names))
                target[[column[s] for s in chosen]] = 1 / (len(live) if k == "equal" else size)
                paid[k] = 0.0 if k == "equal" else COST * np.abs(target - books[k]).sum()
                books[k] = target
                if k != "equal":
                    held[k][days[t]] = chosen
        for k, w in books.items():
            gain = w @ moves[t + 1] - w.sum() * funding * gaps[t] / 365 - paid[k]
            curves[k].append(curves[k][-1] * (1 + gain))
            books[k] = w * (1 + moves[t + 1]) / (1 + gain)
    return {k: pd.Series(v[1:], days[first + 1:]) for k, v in curves.items()}, held


def hot(r, p):
    """追热：每年 1 月第一个交易日换成成交额最大的 10 只，中间一直拿。"""
    money = pd.read_pickle(CACHE / "ohlc.pkl")["dollars"].astype(float).reindex(columns=list(r)).rolling(21).mean().values
    p, days, names, moves = p.ffill(limit=3).notna().values, r.index, list(r), r.fillna(0).values
    inside, w, out = indexes.members("nasdaq100", days), np.zeros(r.shape[1]), [1.0]
    first = int(np.searchsorted(days, "2011-02"))
    for t in range(first, len(days) - 1):
        paid = 0.0
        if t == first or days[t][:4] != days[t - 1][:4]:
            best = rules.busiest({s: money[t - 1, i] for i, s in enumerate(names) if s in inside[t - 1] and p[t, i] and money[t - 1, i] > 0})
            target = np.zeros(len(names))
            target[[names.index(s) for s in best]] = 1 / rules.TOP
            paid, w = COST * np.abs(target - w).sum(), target
        gain = w @ moves[t + 1] - paid
        out.append(out[-1] * (1 + gain))
        w = w * (1 + moves[t + 1]) / (1 + gain)
    return pd.Series(out[1:], days[first + 1:])


def safe(curves, fund):
    """攻守组合：求稳、追热各一半，每月恢复比例；QQQ 收盘低于 200 日线且 VIX 在 20～30 时，隔一天全部换成现金（不计利息）。"""
    from oil import fred
    moves = pd.DataFrame({k: curves[k].pct_change().fillna(curves[k].iloc[0] - 1) for k in ("steady", "hot")})
    line = (1 + fund.fillna(0)).cumprod()
    vix = fred("VIXCLS").reindex(line.index).ffill()
    brake = ((line < line.rolling(200).mean()) & (vix > 20) & (vix <= 30)).astype(float).shift(2).reindex(moves.index).values > 0
    w, out, before = np.zeros(2), [], None
    for i, (day, row) in enumerate(zip(moves.index, moves.values)):
        paid, now = 0.0, (day[:7], brake[i])
        if now != before:
            target = np.zeros(2) if brake[i] else np.full(2, 0.5)
            paid, w, before = COST * np.abs(target - w).sum(), target, now
        gain = w @ row - paid
        out.append(gain)
        w = w * (1 + row) / (1 + gain)
    return (1 + pd.Series(out, moves.index)).cumprod()


def main():
    r, p = pd.read_pickle(CACHE / "indexes.pkl")
    curves, held = run(r, p)
    curves["hot"] = hot(r, p)
    fund = pd.read_pickle(CACHE / "clean.pkl")[0]["returns"].QQQ
    curves["qqq"] = (1 + fund.reindex(curves["strong"].index).fillna(0)).cumprod()
    mix = sum(curves[k].pct_change().fillna(curves[k].iloc[0] - 1) for k in rules.RULES) / len(rules.RULES)
    curves["mix"] = (1 + mix).cumprod()
    curves["safe"] = safe(curves, fund)
    names = {**{k: v[0] for k, v in rules.RULES.items()}, **{k: v[2] for k, v in rules.VARIANTS.items()}, "safe": "攻守组合", "mix": "四条各占四分之一", "qqq": "持有 QQQ", "equal": "100 只等权持有"}
    base, rows = curves["qqq"], []
    ahead = lambda c, days: c.shift(-days) / c - 1
    for k, name in names.items():
        m, worst = indexes.measure(curves[k]), (curves[k] / curves[k].shift(252) - 1).min()
        win = {d: float((ahead(curves[k], d) > ahead(base, d))[ahead(base, d).notna()].mean()) for d in (126, 252, 756)}
        rows.append([name, *(round(float(x), 4) for x in m), round(float(worst), 4), *(round(win[d], 3) for d in (126, 252, 756))])
        print(f"{name:<10}", indexes.text(curves[k]), f"最差一年 {worst:.0%} | 任意起点跑赢 QQQ：半年 {win[126]:.0%} 一年 {win[252]:.0%} 三年 {win[756]:.0%}")
    monthly = pd.DataFrame({k: c.groupby(c.index.str[:7]).last().pct_change() for k, c in curves.items()}).dropna()
    print("月收益相关\n", monthly[[*rules.RULES, "qqq"]].corr().round(2).to_string())
    gap = {k: monthly[k] - monthly["qqq"] for k in rules.RULES}
    print("多少算正常（任意一天起步，八成的时候落在两头之间）")
    spread = lambda x: "～".join(f"{x.quantile(p) * 100:+.0f}" for p in (0.1, 0.9))
    for k in [*rules.RULES, *rules.VARIANTS, "safe", "qqq"]:
        half, year = ((ahead(curves[k], d) - ahead(base, d)).dropna() for d in (126, 252))
        drop = curves[k].rolling(127).apply(lambda v: (v / np.maximum.accumulate(v) - 1).min(), raw=True)
        print(f"  {names[k]}：比 QQQ 半年 {spread(half)} 点、一年 {spread(year)} 点（落后超过 15 点的有 {(year < -0.15).mean():.0%}）；半年内最大回撤 中位 {drop.median():.0%}、最差一成 {drop.quantile(0.1):.0%}")
    print("对 QQQ 月超额 t", {k: round(float(g.mean() / g.std() * len(g) ** 0.5), 2) for k, g in gap.items()}, "年化跟踪差", {k: f"{g.std() * 12 ** .5:.0%}" for k, g in gap.items()})
    (HERE.parent / "docs" / "data" / "rules.json").write_text(json.dumps({"through": r.index[-1], "rows": rows}, ensure_ascii=False), "utf-8")
    print("最近一次", {k: list(v.items())[-1] for k, v in held.items()})


if __name__ == "__main__":
    main()
