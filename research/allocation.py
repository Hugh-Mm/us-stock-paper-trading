"""四条规则、QQQ、黄金、国债和现金怎么搭配。用法：python research/allocation.py（先运行 borrowed.py、structure.py、buypoints.py）

以 10% 为一档，跑遍全部比例，每月恢复原比例；每种都取 8 个调仓日的平均。规则和模拟账户一致（追热每年 1 月换）。
现金按 3 个月国债计息，超过 1 倍的部分按国债利率加 1.5% 付息。夏普都扣掉了现金利率。恢复比例的交易成本很小，没有计入。
"""
import itertools
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import borrowed as b
import brakes
import data
from oil import fred

warnings.filterwarnings("ignore")
RULES, NAMES = ["strong", "steady", "dip", "hot"], ["追强", "求稳", "买回调", "追热", "QQQ", "黄金", "国债", "现金"]
SHIFTS = (0, 2, 4, 6, 8, 11, 14, 17)
DAYS = b.DAYS[b.FIRST + 1:]


def sleeve(job):
    rule, shift = job
    return brakes.simulate(rule, shift=shift, review="year" if rule == "hot" else "month")[0].pct_change().reindex(DAYS).fillna(0).values


def tables():
    """[调仓日][天, 资产] 的日收益。"""
    with ProcessPoolExecutor(4) as pool:
        got = list(pool.map(sleeve, [(r, k) for k in SHIFTS for r in RULES]))
    codes = {"GLD": "usGLD.AM", "IEF": "usIEF.OQ"}
    data.UNIVERSE["code"].update(codes)
    for job in [(k, s, i) for k in ("qfq", "hfq") for s in codes for i in range(len(data.WINDOWS))]:
        data.fetch(job)
    calendar = data.load("qfq", "SPY").index
    rest = [b.FUND.reindex(DAYS).fillna(0).values, *(data.clean(s, calendar)["returns"].reindex(DAYS).fillna(0).values for s in codes),
            (fred("DTB3").reindex(DAYS).ffill() / 100 / 252).values]
    return [np.column_stack([*got[n * 4:n * 4 + 4], *rest]) for n in range(len(SHIFTS))]


MONTH = np.array([d[:7] for d in DAYS])
HEADS = np.flatnonzero(np.r_[True, MONTH[1:] != MONTH[:-1]])
CUT = int(np.searchsorted(DAYS, "2019"))


def paths(table, w):
    """w：[资产, 组合]。返回 [天, 组合] 的日收益。"""
    out = np.empty((len(table), w.shape[1]), "float32")
    for a, z in zip(HEADS, [*HEADS[1:], len(table)]):
        grow = np.cumprod(1 + table[a:z], axis=0) @ w
        out[a:z] = grow / np.vstack([np.ones(w.shape[1]), grow[:-1]]) - 1
    return out


def measure(x, cash):
    """[年化, 回撤, 夏普, 波动]，每项一行。"""
    curve = np.cumprod(1 + x.astype("float64"), axis=0)
    peak = np.maximum.accumulate(np.vstack([np.ones(curve.shape[1]), curve]), axis=0)[1:]
    extra = x - cash[:, None]
    return np.array([curve[-1] ** (252 / len(x)) - 1, (curve / peak - 1).min(0), extra.mean(0) / x.std(0) * 252 ** 0.5, x.std(0) * 252 ** 0.5])


def score(job):
    """一批组合在全期、前段、后段的结果，对 8 个调仓日取平均。"""
    w = job
    out = np.zeros((3, 4, w.shape[1]))
    for t in TABLES:
        x, cash = paths(t, w), t[:, 7]
        for k, (a, z) in enumerate(((0, None), (0, CUT), (CUT, None))):
            out[k] += measure(x[a:z], cash[a:z]) / len(TABLES)
    return out


def name(w):
    return "、".join(f"{n} {v:.0%}" for n, v in zip(NAMES, w) if v > 0.001)


def text(s):
    return f"年化 {s[0, 0]:5.1%} 回撤 {s[0, 1]:4.0%} 夏普 {s[0, 2]:.2f} | 前 {s[1, 0]:.1%} {s[1, 1]:.0%} {s[1, 2]:.2f} | 后 {s[2, 0]:.1%} {s[2, 1]:.0%} {s[2, 2]:.2f}"


def main():
    global TABLES
    TABLES = tables()
    bars = np.array(list(itertools.combinations(range(17), 7)))
    grid = (np.diff(np.column_stack([np.full(len(bars), -1), bars, np.full(len(bars), 17)]), axis=1) - 1).T / 10
    with ProcessPoolExecutor(4) as pool:  # 子进程继承 TABLES
        s = np.concatenate(list(pool.map(score, [grid[:, i:i + 600] for i in range(0, grid.shape[1], 600)])), axis=2)
    print(f"共 {grid.shape[1]} 种比例\n\n## 单独持有")
    find = lambda **k: int(np.flatnonzero(np.all(np.isclose(grid, np.array([k.get(n, 0) for n in NAMES])[:, None]), axis=0))[0])
    for n in NAMES:
        print(f"  {n}：{text(s[:, :, find(**{n: 1})])}")
    base = [find(QQQ=k / 10, 现金=1 - k / 10) for k in range(11)]
    print("\n## 不同回撤上限下，全期年化最高的（事后最优）；对照：QQQ 加现金")
    for limit in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        ok = np.flatnonzero(s[0, 1] >= -limit)
        i = ok[np.argmax(s[0, 0, ok])]
        j = max((k for k in base if s[0, 1, k] >= -limit), key=lambda k: s[0, 0, k])
        near = ok[np.argsort(-s[0, 0, ok])[:50]]
        print(f"  {limit:.0%}：{name(grid[:, i])}｜{text(s[:, :, i])}\n       前 50 名平均：{name(grid[:, near].mean(1).round(2))}｜对照 {name(grid[:, j])} 年化 {s[0, 0, j]:.1%}")
    print("\n## 只用 2011–2018 年挑（同等波动下年化最高），看 2019 年以后")
    for limit in (0.06, 0.08, 0.10, 0.12, 0.15, 0.18):
        ok = np.flatnonzero(s[1, 3] <= limit)
        near = ok[np.argsort(-s[1, 0, ok])[:50]]
        i = near[0]
        w = grid[:, near].mean(1)
        after = score(np.column_stack([w, grid[:, base]]))
        k = int(np.argmin(np.abs(after[2, 3, 1:] - after[2, 3, 0]))) + 1
        print(f"  波动 {limit:.0%}：第一名 {name(grid[:, i])}｜{text(s[:, :, i])}\n       前 50 名平均 {name(w.round(2))}｜{text(after[:, :, 0])}\n       后段波动相同的 {name(grid[:, base[k - 1]])}：后段 {after[2, 0, k]:.1%} {after[2, 1, k]:.0%} {after[2, 2, k]:.2f}")
    print("\n  前后两段夏普排名的相关系数", round(float(pd.Series(s[1, 2]).rank().corr(pd.Series(s[2, 2]).rank())), 2))
    both = np.minimum(pd.Series(s[1, 2]).rank(pct=True).values, pd.Series(s[2, 2]).rank(pct=True).values)
    top = np.argsort(-both)[:50]
    print("  两段夏普都靠前的 50 种平均：", name(grid[:, top].mean(1).round(2)), "｜第一名", name(grid[:, top[0]]), text(s[:, :, top[0]]))

    plain = {"四条等分": [.25] * 4 + [0] * 4, "求稳 50、追热 50": [0, .5, 0, .5, 0, 0, 0, 0], "追热 60、黄金 20、国债 20": [0, 0, 0, .6, 0, .2, .2, 0], "求稳 30、追热 40、黄金 20、国债 10": [0, .3, 0, .4, 0, .2, .1, 0],
             "求稳 40、追热 40、黄金 20": [0, .4, 0, .4, 0, .2, 0, 0], "求稳 30、追热 30、黄金 20、国债 20": [0, .3, 0, .3, 0, .2, .2, 0], "四条合占 60、黄金 20、国债 20": [.15] * 4 + [0, .2, .2, 0], "QQQ 60、黄金 20、国债 20": [0, 0, 0, 0, .6, .2, .2, 0],
             "QQQ 100": [0, 0, 0, 0, 1, 0, 0, 0]}
    w = np.array(list(plain.values())).T
    m = score(w)
    print("\n## 几种整数搭配")
    for k, n in enumerate(plain):
        print(f"  {n}：{text(m[:, :, k])}")
    print("\n## 同一个组合放多少仓位（剩下的是现金，超过 100% 是借钱）")
    for n in ("求稳 40、追热 40、黄金 20", "求稳 50、追热 50", "QQQ 100"):
        mix, rows = np.array(plain[n])[:, None], []
        for size in (0.25, 0.5, 0.75, 1, 1.25, 1.5, 2):
            got = []
            for t in TABLES:
                x, cash = paths(t, mix)[:, 0].astype(float), t[:, 7]
                y = size * x + (1 - size) * (cash + (0.015 / 252 if size > 1 else 0))
                got.append(measure(y[:, None], cash)[:3, 0])
            a = np.mean(got, axis=0)
            rows.append(f"{size:.0%} {a[0]:.1%}/{a[1]:.0%}/{a[2]:.2f}")
        print(f"  {n}：" + "  ".join(rows))


if __name__ == "__main__":
    main()
