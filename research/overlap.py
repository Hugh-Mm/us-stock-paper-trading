"""追强和追热是不是同一个策略。用法：python research/overlap.py（先运行 borrowed.py 生成行情缓存）

追强：纳指 100 里半年涨幅最大的 10 只，每月换；追热：近 21 个交易日成交额最大的 10 只，每年 1 月换。
拆开比较时两边都按月换，等权，单边成本 0.07%，不收资金费。
"""
import json
import warnings

import numpy as np
import pandas as pd

import borrowed as b
import rules as past
from data import CACHE, HERE

warnings.filterwarnings("ignore")
P, OK, DAYS = b.C.ffill(limit=3).values, b.inside(b.NDX), b.DAYS
R = np.nan_to_num(b.C.ffill().pct_change(fill_method=None).values)
MONEY = b.T["dollars"].astype(float).rolling(21, min_periods=15).mean().values
GAIN = np.full(P.shape, np.nan)
GAIN[126:] = P[126:] / P[:-126] - 1
STARTS = [t for t in range(b.FIRST, len(DAYS) - 1) if DAYS[t][:7] != DAYS[t - 1][:7]]


def top(score, t, n, allowed=None):
    """t 日收盘时，允许范围内分数最高的 n 只。"""
    ok = OK[t] & np.isfinite(score[t]) & np.isfinite(P[t + 1])
    if allowed is not None:
        ok &= np.isin(np.arange(len(ok)), allowed)
    x = np.where(ok, score[t], -np.inf)
    return [i for i in np.argsort(-x)[:n] if np.isfinite(x[i])]


strong = lambda t, n=10: [i for i in top(GAIN, t, n) if GAIN[t, i] > 0]
hot = lambda t, n=10: top(MONEY, t, n)


def run(pick, shift=0):
    w, out, days = np.zeros(P.shape[1]), [], {t + shift for t in STARTS}
    for t in range(b.FIRST, len(DAYS) - 1):
        paid = 0.0
        if t in days:
            target = np.zeros(len(w))
            chosen = pick(t - 1)
            if chosen:
                target[chosen] = 1 / len(chosen)
            paid, w = b.COST * np.abs(target - w).sum(), target
        gain = w @ R[t + 1] - paid
        out.append(gain)
        w = w * (1 + R[t + 1]) / (1 + gain)
    return pd.Series(out, DAYS[b.FIRST + 1:])


def text(x):
    s = b.stats((1 + x).cumprod())
    return f"年化 {s[0]:.1%} 回撤 {s[1]:.0%} 夏普 {s[2]:.2f}（前 {s[3]:.2f} 后 {s[4]:.2f}）"


def month(x):
    return (1 + x).groupby(x.index.str[:7]).prod() - 1


def fit(y, *xs):
    x = np.column_stack([np.ones(len(y)), *xs])
    c, *_ = np.linalg.lstsq(x, y.values, rcond=None)
    u = y.values - x @ c
    se = (np.linalg.inv(x.T @ x)[0, 0] * (u @ u) / (len(y) - x.shape[1])) ** 0.5
    return c, c[0] / se


def main():
    s, h = {t: strong(t - 1) for t in STARTS}, {t: hot(t - 1) for t in STARTS}
    common = pd.Series({DAYS[t][:7]: len(set(s[t]) & set(h[t])) for t in STARTS})
    print("## 选股重叠：每月 10 只里平均相同", round(common.mean(), 1), "只（随机约 1 只）；", common.value_counts().sort_index().to_dict())
    print("  按年", common.groupby(common.index.str[:4]).mean().round(1).to_dict())
    place = {k: pd.DataFrame(np.where(OK, x, np.nan)[[t - 1 for t in STARTS]]).rank(axis=1, pct=True).values for k, x in (("涨幅", GAIN), ("成交额", MONEY))}
    mean = lambda kind, chosen: np.nanmean([place[kind][n, i] for n, t in enumerate(STARTS) for i in chosen[t]])
    print(f"  追强的股票成交额平均排在前 {1 - mean('成交额', s):.0%}；追热的股票半年涨幅平均排在前 {1 - mean('涨幅', h):.0%}")
    rank = [pd.Series(u).corr(pd.Series(v)) for u, v in zip(place["涨幅"], place["成交额"])]
    print(f"  全部成分股里，半年涨幅和成交额的排名相关 {np.nanmean(rank):.2f}")
    count = lambda d: pd.Series([b.NAMES[i] for v in d.values() for i in v]).value_counts()
    a, z = count(s), count(h)
    print("  追强最常选", a.head(8).to_dict(), "共", len(a), "只；追热最常选", z.head(8).to_dict(), "共", len(z), "只")

    stocks, price = pd.read_pickle(CACHE / "indexes.pkl")
    curves, _ = past.run(stocks, price)
    curves["hot"] = past.hot(stocks, price)
    live = {k: pd.Series(curves[k]).pct_change().fillna(curves[k].iloc[0] - 1) for k in ("strong", "hot")}
    q = b.QQQ.pct_change().reindex(live["strong"].index).fillna(0)
    ms, mh, mq = month(live["strong"]), month(live["hot"]), month(q)
    print(f"\n## 收益（正式规则）：月收益相关 {ms.corr(mh):.2f}；扣掉 QQQ 后的超额相关 {(ms - mq).corr(mh - mq):.2f}")
    for name, y, x in (("追强", ms, mh), ("追热", mh, ms)):
        (c1, t1), (c2, t2) = fit(y, mq), fit(y, mq, x)
        print(f"  {name}：扣大盘后每年 {c1[0] * 12:+.1%}（t {t1:.1f}）；再扣掉另一条规则 {c2[0] * 12:+.1%}（t {t2:.1f}）")
    bad = mq <= mq.quantile(0.1)
    print(f"  QQQ 最差一成月份：QQQ {mq[bad].mean():.1%} 追强 {ms[bad].mean():.1%} 追热 {mh[bad].mean():.1%}")
    year = lambda x: (1 + x).groupby(x.index.str[:4]).prod() - 1
    print("  逐年 追强/追热/QQQ", " ".join(f"{k}:{u:.0%}/{v:.0%}/{w:.0%}" for k, u, v, w in zip(year(q).index, year(live["strong"]), year(live["hot"]), year(q))))

    only = lambda x, y: [i for i in x if i not in set(y)]
    ways = {
        "追强（每月）": strong, "追热（每月）": hot,
        "两条都选中的": lambda t: only(strong(t), only(strong(t), hot(t))), "只有追强选中的": lambda t: only(strong(t), hot(t)), "只有追热选中的": lambda t: only(hot(t), strong(t)),
        "成交最热 20 只里涨幅最大 10 只": lambda t: top(GAIN, t, 10, hot(t, 20)), "成交最热 30 只里涨幅最大 10 只": lambda t: top(GAIN, t, 10, hot(t, 30)),
        "涨幅前 30 只里成交最热 10 只": lambda t: top(MONEY, t, 10, strong(t, 30)), "成交额最大 20 只": lambda t: hot(t, 20),
    }
    print(f"\n## 拆开看，都按月换。QQQ {text(q)}")
    for name, pick in ways.items():
        x = run(pick)
        shifts = [b.stats((1 + run(pick, k)).cumprod())[2] for k in (4, 8, 12, 16)]
        empty = np.mean([not pick(t - 1) for t in STARTS])
        print(f"  {name}：{text(x)} 换调仓日夏普 {min(shifts):.2f}～{max(shifts):.2f}{f' 空仓月 {empty:.0%}' if empty else ''}")
    half = (live["strong"] + live["hot"]) / 2
    print(f"  正式规则各一半：{text(half)}；单独追强 {text(live['strong'])}；单独追热 {text(live['hot'])}")

    now = json.loads((HERE.parent / "docs" / "data" / "compare.json").read_text())["books"]
    x, y = set(now["strong"]["positions"]), set(now["hot"]["positions"])
    print("\n## 现在持仓：相同", sorted(x & y), "只在追强", sorted(x - y), "只在追热", sorted(y - x))


if __name__ == "__main__":
    main()
