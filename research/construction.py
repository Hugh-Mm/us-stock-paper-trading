"""组合怎么搭还能不能改进。用法：python research/construction.py（先运行 borrowed.py）

一、每条规则：同一家公司的两类股票只算一次、按波动分配仓位、分四批错开调仓日。
二、用“满 N 周没涨才卖”代替按月换股：在纳指 100 和标普 500 两个股票池里都试，看是不是碰巧。
三、求稳加追热：求稳换到标普 500 里选；危险时（大盘弱且 VIX 20～30）全部空仓、只减追热、或把追热换成求稳。
每种做法都取 8 个调仓日的平均。规则和模拟账户一致（追热每年 1 月换），单边成本 0.07%。
"""
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

import borrowed as b
import brakes
from buypoints import qqq
from oil import fred

warnings.filterwarnings("ignore")
SHIFTS = (0, 2, 4, 6, 8, 11, 14, 17)
MOVES = np.nan_to_num(b.C.ffill().pct_change(fill_method=None).values)
RISK = pd.DataFrame(MOVES).where(pd.DataFrame(b.c).notna()).rolling(126, min_periods=100).std().values
MONEY = b.T["dollars"].astype(float).rolling(21, min_periods=15).mean().values
SAME = {b.AT[s]: k for k, group in enumerate((("GOOGL", "GOOG"), ("FOXA", "FOX"), ("DISCA", "DISCK"), ("LBTYA", "LBTYK"), ("LMCA", "LMCK"), ("LSXMA", "LSXMK"), ("BATRA", "BATRK"),
                                              ("LILA", "LILAK"), ("VIAB", "VIA"), ("NWSA", "NWS"), ("CMCSA", "CMCSK"))) for s in group if s in b.AT}


@lru_cache(None)
def sp500():
    """求稳的选法用在当时的标普 500 上：每天的前 60 名。"""
    c, inside = brakes.c, b.inside(b.SPX)
    past = pd.DataFrame(c).pipe(lambda x: x / x.shift(126) - 1).values
    calm = -pd.DataFrame(c).pct_change(fill_method=None).rolling(126, min_periods=120).std().values
    place = lambda x: pd.DataFrame(np.where(inside, x, np.nan)).rank(axis=1, pct=True).values
    score, out = np.where(inside & np.isfinite(c) & (past > 0), place(past) + place(calm), np.nan), {}
    for t in range(b.FIRST - 1, len(b.DAYS)):
        found = np.flatnonzero(np.isfinite(score[t]))
        out[t] = found[np.argsort(-score[t, found], kind="stable")][:60].tolist()
    return out


def choose(rule, t, held, merge, size=10):
    ranked = sp500()[t] if rule == "sp500" else brakes.ranking(rule)[t]
    if merge:  # 追热把两类股票的成交额加起来，其他规则只保留成交额较大的一类
        money = lambda i: np.nan_to_num(MONEY[t, i])
        best, total = {}, {}
        for i in sorted(ranked, key=lambda i: -money(i)):
            k = SAME.get(i, -1 - i)
            best.setdefault(k, i)
            total[k] = total.get(k, 0) + money(i)
        ranked = [best[k] for k in sorted(total, key=lambda k: -total[k])] if rule == "hot" else [i for i in ranked if i in set(best.values())]
    stay = [i for i in ranked[:20 if rule == "dip" else size] if i in held][:size]
    return stay + [i for i in ranked if i not in stay][:size - len(stay)]


def run(job):
    rule, shift, merge, by_risk, size = job
    when = {t + shift for t in brakes.MONTH if rule != "hot" or b.DAYS[t][5:7] == "01"} | {b.FIRST}
    w, out = np.zeros(MOVES.shape[1]), []
    for t in range(b.FIRST, len(b.DAYS) - 1):
        paid = 0.0
        if t in when:
            chosen = [i for i in choose(rule, t - 1, set(np.flatnonzero(w > 0)), merge, size) if b.c[t, i] == b.c[t, i]]
            target = np.zeros(len(w))
            if chosen:
                share = np.ones(len(chosen)) / len(chosen)
                if by_risk:
                    share = 1 / np.clip(np.nan_to_num(RISK[t - 1, chosen], nan=0.03), 0.005, None)
                    share = np.minimum(share / share.sum(), 0.2)
                    share /= share.sum()
                target[chosen] = share * len(chosen) / size
            paid, w = b.COST * np.abs(target - w).sum(), target
        gain = w @ MOVES[t + 1] - paid
        out.append(gain)
        w = w * (1 + MOVES[t + 1]) / (1 + gain)
    return job, pd.Series(out, b.DAYS[b.FIRST + 1:])


def blend(calm, hot, danger, cash, normal, bad):
    """两份钱每月恢复比例；danger 变化时切换到另一套比例。"""
    x, w, key, out = np.column_stack([calm.values, hot.values]), np.zeros(2), None, []
    for i, day in enumerate(calm.index):
        now, paid = (day[:7], danger[i]), 0.0
        if now != key:
            target = np.array(bad if danger[i] else normal, float)
            paid, w, key = b.COST * np.abs(target - w).sum(), target, now
        gain = w @ x[i] + (1 - w.sum()) * cash[i] - paid
        out.append(gain)
        w = w * (1 + x[i]) / (1 + gain)
    return pd.Series(out, calm.index)


def stalled(job):
    """weeks 为 None 时按月换股，否则一直拿到满 weeks 周没涨。"""
    rule, weeks, shift = job
    original = brakes.ranking
    if rule == "sp500":
        brakes.ranking = lambda _: sp500()
    how = {"shift": shift} if weeks is None else {"need": (weeks, 0.0), "review": None, "start": shift * 3}
    try:
        curve, count = brakes.simulate("steady" if rule == "sp500" else rule, **how)
    finally:
        brakes.ranking = original
    return job, curve.pct_change().fillna(0), count


def text(runs):
    m = np.mean([b.stats((1 + x).cumprod()) for x in runs], axis=0)
    return f"年化 {m[0]:.1%} 回撤 {m[1]:.0%} 夏普 {m[2]:.2f}（前 {m[3]:.2f} 后 {m[4]:.2f}）"


def main():
    jobs = [(r, k, m, v, 10) for r in brakes.RULES for k in SHIFTS for m in (False, True) for v in (False, True)] + [("sp500", k, False, False, n) for k in SHIFTS for n in (10, 20)]
    with ProcessPoolExecutor(4) as pool:
        got = dict(pool.map(run, jobs, chunksize=4))
    pick = lambda r, m=False, v=False, n=10: [got[(r, k, m, v, n)] for k in SHIFTS]
    for r, title in brakes.RULES.items():
        four = sum((1 + got[(r, k, False, False, 10)]).cumprod() for k in (0, 4, 8, 14)) / 4
        print(f"## {title}\n  原规则：{text(pick(r))}\n  同一家公司只算一次：{text(pick(r, True))}\n  按波动分配：{text(pick(r, False, True))}\n  分四批错开：{text([four.pct_change().fillna(four.iloc[0] - 1)])}")
    weeks = (None, 10, 12, 14, 16)
    with ProcessPoolExecutor(4) as pool:
        slow = {j: (x, n) for j, x, n in pool.map(stalled, [(r, w, k) for r in ("steady", "sp500", "strong", "dip", "hot") for w in weeks for k in SHIFTS], chunksize=4)}
    print("\n## 满 N 周没涨才卖，代替按月换股")
    for r, title in (("steady", "求稳（纳指 100）"), ("sp500", "求稳（标普 500）"), ("strong", "追强"), ("dip", "买回调"), ("hot", "追热")):
        for w in weeks:
            runs = [slow[(r, w, k)] for k in SHIFTS]
            print(f"  {title} {'按月换股' if w is None else f'{w} 周'}：{text([x for x, _ in runs])} {np.mean([n for _, n in runs]):.0f} 笔")
    q, days = qqq(), b.DAYS[b.FIRST + 1:]
    vix = fred("VIXCLS").reindex(q.index).ffill(limit=5)
    danger = ((q < q.rolling(200).mean()) & (vix > 20) & (vix <= 30)).astype(float).shift(2).reindex(days, method="ffill").fillna(0).values > 0
    cash = (fred("DTB3").reindex(days).ffill() / 100 / 252).fillna(0).values
    print("\n## 求稳加追热各一半")
    for title, source in (("求稳在纳指 100 里选", pick("steady")), ("求稳在标普 500 里选 10 只", pick("sp500")), ("求稳在标普 500 里选 20 只", pick("sp500", n=20))):
        print(f"  {title}，单独：{text(source)}")
        for how, bad in (("不减仓", (.5, .5)), ("危险时全部空仓（现用）", (0, 0)), ("危险时只减追热", (.5, 0)), ("危险时追热换成求稳", (1, 0))):
            print(f"    {how}：{text([blend(a, h, danger, cash, (.5, .5), bad) for a, h in zip(source, pick('hot'))])}")


if __name__ == "__main__":
    main()
