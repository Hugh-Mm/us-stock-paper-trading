"""把 6 组指标全部排列组合并回测。用法：python research/combos.py（先运行 data.py，约需 5 分钟）

信号在当日收盘确认，下一交易日收盘买入，持有 5 或 20 个交易日。超额收益 = 该股票 − 同一股票池等权平均。
"""
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from data import CACHE, HERE
from signals import GROUPS, compute
from vix import read_vix

HOLDS, COST, SPLIT = (5, 20), 0.0014, "2019"  # COST 为一买一卖


def prepare():
    tables, pools = pd.read_pickle(CACHE / "clean.pkl")
    names = [s for s in tables["returns"] if s not in ("SPY", "QQQ")]
    r, price, dollars = (tables[k][names] for k in ("returns", "price", "dollars"))
    close = (1 + r.fillna(0)).cumprod().where(price.notna())
    eligible = (price.notna().rolling(253).sum() >= 250) & (price >= 5) & (dollars.rolling(60).median() >= 2e7)
    gap = (1 + r) / (1 + tables["intraday"][names]) - 1
    vix = read_vix(path=CACHE / "vix.csv")
    return tables, pools, r, eligible, compute(close, gap, dollars, vix, eligible), vix


TABLES, POOLS, R, ELIGIBLE, SIGNALS, VIX = prepare()
DAYS = R.index
FIRST = int(np.searchsorted(DAYS, "2011-02"))
EARLY = DAYS < SPLIT
COMBOS = [tuple(k for k in c if k) for c in itertools.product(*[[None] + [k for k, _ in items] for _, items in GROUPS])]
COMBOS = [c for c in COMBOS if c and c not in (("fear",), ("relief",), ("calm",))]  # 只有情绪时无法区分个股，用 episodes 单独看大盘


def arrays(pool):
    columns = POOLS[pool]
    r, ok = R[columns].values, ELIGIBLE[columns].values
    tradable = np.vstack([np.zeros((1, len(columns)), bool), ok[:-1]]) & ~np.isnan(r)
    average = np.nansum(np.where(tradable, r, 0), 1) / np.maximum(1, tradable.sum(1))
    excess = np.where(np.isnan(r), 0, r - average[:, None])
    signals = {k: (v[columns].values & ok) for k, v in SIGNALS.items()}
    growth = np.cumprod(1 + np.nan_to_num(r), 0)
    base = np.cumprod(1 + average)
    forward = {}
    for h in HOLDS:
        f = np.full(r.shape, np.nan)
        f[:-1 - h] = growth[1 + h:] / growth[1:-h] - (base[1 + h:] / base[1:-h])[:, None]
        forward[h] = f
    return signals, excess, ~np.isnan(r), forward


def weights(mask, h):
    """每天持有最近 h 天内触发的信号，等权。信号日 t，t+1 收盘买入，从 t+2 起计收益。"""
    total = np.cumsum(mask, 0, dtype=np.int32)
    held = np.zeros(mask.shape, np.float32)
    held[2:] = total[:-2]
    held[2 + h:] -= total[:-2 - h]
    return held


def t_value(x):
    return x.mean() / x.std() * len(x) ** 0.5 if len(x) > 60 and x.std() > 0 else np.nan


def evaluate(job):
    pool, part, shifts = job
    signals, excess, known, forward = arrays(pool)
    rolled = [(np.roll(excess, s, 0).astype(np.float32), np.roll(known, s, 0).astype(np.float32)) for s in shifts]
    results, null = [], []
    for combo in part:
        mask = np.logical_and.reduce([signals[k] for k in combo])
        mask[:FIRST] = False
        row = []
        for h in HOLDS:
            f = forward[h][mask]
            f = f[~np.isnan(f)]
            held = weights(mask, h)
            count = held.sum(1)
            active = count > 0
            daily = (held * excess).sum(1)[active] / count[active] - COST / h
            early = EARLY[active]
            row.append([int(mask.sum()), float(f.mean() - COST) if len(f) else np.nan, float((f > COST).mean()) if len(f) else np.nan,
                        t_value(daily[early]), t_value(daily[~early]), int(active[EARLY].sum()), int(active[~EARLY].sum())])
            if h == 20 and shifts:
                line = []
                for e, k in rolled:
                    c = (held * k).sum(1)
                    a = c > 0
                    d = (held * e).sum(1)[a] / c[a] - COST / h
                    line.append((t_value(d[EARLY[a]]), t_value(d[~EARLY[a]])))
                null.append(line)
        results.append(row)
    return results, null


def run(shifts, workers=4):
    out, null = {}, {}
    with ProcessPoolExecutor(workers) as executor:
        for pool in POOLS:
            parts = [COMBOS[i::workers] for i in range(workers)]
            done = list(executor.map(evaluate, [(pool, p, shifts) for p in parts]))
            table, fake = [None] * len(COMBOS), [None] * len(COMBOS)
            for i, (rows, lines) in enumerate(done):
                table[i::workers] = rows
                if shifts:
                    fake[i::workers] = lines
            out[pool], null[pool] = np.array(table, float), np.array(fake, float) if shifts else None
    return out, null


def episodes(key, gap=21):
    """情绪信号会连续多天成立，这里每隔 21 个交易日只算一次，返回独立的入场结果。"""
    spy = (1 + TABLES["returns"].SPY.fillna(0)).cumprod()
    ahead = spy.shift(-gap) / spy.shift(-1) - 1
    starts = []
    for i in np.flatnonzero(SIGNALS[key][R.columns[0]].values):
        if i >= FIRST and (not starts or i - starts[-1] >= gap):
            starts.append(i)
    return ahead.iloc[starts].dropna(), float(ahead.iloc[FIRST:].mean())


def survivors(early, late, enough):
    return ((early > 2) & (late > 2) & enough).sum(axis=0)


def export(tables, null, path):
    """按“每组选第几个”的顺序写成紧凑数组，网页据此直接定位任意组合。"""
    order = list(itertools.product(*[range(len(items) + 1) for _, items in GROUPS]))
    position = {c: i for i, c in enumerate(COMBOS)}
    number = lambda x, k: None if np.isnan(x) else round(x * k)
    rows = []
    for pick in order:
        i = position.get(tuple(GROUPS[g][1][n - 1][0] for g, n in enumerate(pick) if n))
        rows.append(None if i is None else [[[int(t[i, h, 0]), number(t[i, h, 1], 1e4), number(t[i, h, 2], 1e3),
                                              number(t[i, h, 3], 100), number(t[i, h, 4], 100)] for h in range(2)]
                                            for t in tables.values()])
    check = {}
    for pool, t in tables.items():
        enough = (t[:, 1, 0] >= 200) & (t[:, 1, 5] >= 150) & (t[:, 1, 6] >= 150)
        fake = survivors(null[pool][:, :, 0], null[pool][:, :, 1], enough[:, None])
        check[pool] = {"tested": int(enough.sum()), "passed": int(survivors(t[:, 1, 3], t[:, 1, 4], enough)),
                       "chance": float(fake.mean()), "best": float(np.nanmax(np.fmin(t[enough, 1, 3], t[enough, 1, 4]))),
                       "chance_best": float(np.median([np.nanmax(np.fmin(null[pool][enough, k, 0], null[pool][enough, k, 1]))
                                                       for k in range(null[pool].shape[1])]))}
    mood = []
    for key in ("fear", "relief", "calm"):
        result, usual = episodes(key)
        mood.append({"key": key, "times": len(result), "mean": float(result.mean()), "win": float((result > 0).mean()), "usual": usual})
    path.write_text(json.dumps({"through": DAYS[-1], "pools": {k: len(v) for k, v in POOLS.items()}, "holds": HOLDS,
                                "groups": [[g, items] for g, items in GROUPS], "check": check, "mood": mood, "rows": rows},
                               ensure_ascii=False, separators=(",", ":")), "utf-8")
    print(check, mood, sep="\n")


if __name__ == "__main__":
    shifts = [int(x) for x in np.random.default_rng(7).integers(300, len(DAYS) - 300, 40)]
    tables, null = run(shifts)
    pd.to_pickle((COMBOS, tables, null), CACHE / "combos.pkl")
    print("组合数", len(COMBOS))
    export(tables, null, HERE.parent / "docs" / "data" / "combos.json")
