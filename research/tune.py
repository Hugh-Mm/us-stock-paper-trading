"""给四条规则、减仓规则和攻守组合调参数。用法：python research/tune.py strong|steady|dip|hot|size|timing|mix（先运行 borrowed.py）

每组参数都取 4 个调仓起点的平均，避免被某个调仓日的运气影响。
检验办法：把 2011 年以来分成 4 段，每次用其中 3 段挑参数，放到没参与挑选的那一段，和现用参数比；4 段合起来才是调参真正能带来的改善。
最后把挑出的参数放到当时的标普 500 里，看是不是只对纳指 100 有效。
信号用前一天收盘的数据，调仓日收盘成交，单边成本 0.07%，不收资金费。
"""
import itertools
import math
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import borrowed as b

warnings.filterwarnings("ignore")
COST, DAYS, FIRST = b.COST, b.DAYS, b.FIRST
CUTS = [FIRST, *(int(np.searchsorted(DAYS, y)) for y in ("2015", "2019", "2023")), len(DAYS)]
BLOCKS = ["2011–2014", "2015–2018", "2019–2022", "2023–2026"]
STARTS = [t for t in range(FIRST, len(DAYS)) if DAYS[t][:7] != DAYS[t - 1][:7]]
PHASES = 4

GRIDS = {
    "strong": {"回看天数": (42, 63, 84, 126, 168, 189, 252), "跳过最近": (0, 10, 21), "只数": (5, 8, 10, 15, 20), "留到第几名": (1, 1.5, 2, 3), "隔几个月": (1, 2, 3)},
    "steady": {"回看天数": (63, 126, 189, 252), "波动天数": (42, 63, 126, 252), "涨幅权重": (0.25, 0.35, 0.5, 0.65, 0.75), "只数": (5, 8, 10, 15, 20), "留到第几名": (1, 1.5, 2, 3), "隔几个月": (1, 2, 3)},
    "dip": {"回看天数": (63, 126, 189, 252), "强势范围": (0.2, 0.3, 0.4, 0.5), "RSI 天数": (7, 14, 21), "只数": (5, 8, 10, 15), "留到第几名": (1, 1.5, 2, 3), "隔几个月": (1, 2)},
    "hot": {"成交额天数": (5, 10, 21, 63, 126, 252), "只数": (3, 5, 7, 10, 12, 15, 20), "留到第几名": (1, 1.5, 2), "隔几个月": (1, 3, 6, 12), "仓位": ("相同", "按成交额的平方根", "按成交额"), "只要在涨的": (0, 126, 252)},
}
DEFAULT = {
    "strong": (126, 0, 10, 1, 1), "steady": (126, 126, 0.5, 10, 1, 1), "dip": (126, 0.3, 14, 10, 2, 1), "hot": (21, 10, 1, 12, "相同", 0),
}
SCORE = {"strong": 2, "steady": 3, "dip": 3, "hot": 1}  # 前几个参数决定排名，其余决定怎么持有


class Pool:
    """一个股票池的行情，只保留曾是成分股的股票。"""

    def __init__(self, sets):
        inside = b.inside(sets)
        self.keep = np.flatnonzero(inside[FIRST - 1:].any(0))
        self.inside = inside[:, self.keep]
        self.price = b.C.values[:, self.keep].astype(float)
        self.moves = np.nan_to_num(b.C.ffill().pct_change(fill_method=None).values[:, self.keep])
        self.dollars = b.T["dollars"].astype(float).values[:, self.keep]
        self.cache = {}

    def get(self, name, n, skip=0):
        """指标在每个交易日收盘后的数值。"""
        key = (name, n, skip)
        if key not in self.cache:
            p = pd.DataFrame(self.price)
            if name == "gain":
                x = p.shift(skip) / p.shift(n) - 1
            elif name == "calm":
                x = -p.pct_change(fill_method=None).rolling(n, min_periods=int(n * 0.9)).std()
            elif name == "money":
                x = pd.DataFrame(self.dollars).rolling(n, min_periods=max(4, int(n * 0.7))).mean()
            else:
                change = p.diff()
                up, down = (v.ewm(alpha=1 / n, min_periods=60).mean() for v in (change.clip(lower=0), -change.clip(upper=0)))
                x = 100 - 100 / (1 + up / down)
            self.cache[key] = x.values
        return self.cache[key]

    def place(self, x):
        """在成分股里的名次，0～1，越大越高。"""
        return pd.DataFrame(np.where(self.inside & np.isfinite(self.price), x, np.nan)).rank(axis=1, pct=True).values


def scores(pool, rule, head):
    ok = pool.inside & np.isfinite(pool.price)
    if rule == "strong":
        x = pool.get("gain", head[0], head[1])
        return np.where(ok & (x > 0), x, np.nan), None
    if rule == "steady":
        gain = pool.get("gain", head[0])
        x = head[2] * pool.place(gain) + (1 - head[2]) * pool.place(pool.get("calm", head[1]))
        return np.where(ok & (gain > 0), x, np.nan), None
    if rule == "dip":
        gain = pool.get("gain", head[0])
        return np.where(ok & (gain > 0) & (pool.place(gain) > 1 - head[1]), -pool.get("rsi", head[2]), np.nan), None
    x = pool.get("money", head[0])
    return np.where(ok, x, np.nan), x


def schedule(every, phase):
    """调仓日。每月调仓时错开日子；隔几个月调仓时把月份也错开。第一天总要建仓。"""
    shift = (0, 5, 10, 15)[phase]
    month = {1: 0, 2: phase % 2, 3: phase % 3, 6: (0, 2, 3, 5)[phase], 12: (0, 3, 6, 9)[phase]}[every]
    first = next(k for k, t in enumerate(STARTS) if int(DAYS[t][5:7]) % every == (1 + month) % every)
    days = [t + shift for t in STARTS[first::every] if t + shift < len(DAYS) - 1]
    return days if days[0] == FIRST else [FIRST, *days]


def hold(pool, order, count, days, size, keep, weight=None):
    """order[t]：t 日收盘后的排名。返回每天的收益。"""
    out, now, share = np.zeros(len(DAYS)), {}, np.zeros(0)
    limit = int(math.ceil(size * keep))
    for k, t in enumerate(days):
        ranked = [i for i in order[t - 1, :count[t - 1]].tolist() if pool.price[t, i] == pool.price[t, i]]
        stay = [i for i in ranked[:limit] if i in now][:size]
        chosen = stay + [i for i in ranked if i not in stay][:size - len(stay)]
        if weight is None or not chosen:
            target = np.full(len(chosen), 1 / size)
        else:
            w = weight(np.nan_to_num(pool.get("money", 21)[t - 1, chosen]))
            target = w / w.sum() * len(chosen) / size
        old = dict(now)
        cost = COST * (sum(abs(v - old.pop(i, 0.0)) for i, v in zip(chosen, target)) + sum(old.values()))
        end = days[k + 1] if k + 1 < len(days) else len(DAYS) - 1
        if chosen:
            grow = np.cumprod(1 + pool.moves[t + 1:end + 1][:, chosen], axis=0) * target
            total = grow.sum(1) + 1 - target.sum()
            out[t + 1:end + 1] = total / np.concatenate([[1.0], total[:-1]]) - 1
            now = dict(zip(chosen, (grow[-1] / total[-1]).tolist()))
        else:
            now = {}
        out[t + 1] -= cost
    return out


WEIGHTS = {"相同": None, "按成交额的平方根": np.sqrt, "按成交额": lambda x: x}


def runs(pool, rule, head, tails, top=60):
    """同一套排名下，各种持有方式的每日收益 [参数][起点]。"""
    score, _ = scores(pool, rule, head)
    found = {}
    order = np.argsort(np.where(np.isfinite(score), -score, np.inf), axis=1, kind="stable")[:, :top]
    count = np.minimum(np.isfinite(score).sum(1), top)
    for tail in tails:
        size, keep, every = tail[:3]
        o, c = order, count
        if rule == "hot" and tail[4]:
            key = tail[4]
            if key not in found:
                rising = np.where(pool.get("gain", key) > 0, score, np.nan)
                found[key] = (np.argsort(np.where(np.isfinite(rising), -rising, np.inf), axis=1, kind="stable")[:, :top], np.minimum(np.isfinite(rising).sum(1), top))
            o, c = found[key]
        weight = WEIGHTS[tail[3]] if rule == "hot" else None
        yield tail, [hold(pool, o, c, schedule(every, p), size, keep, weight) for p in range(PHASES)]


def summary(daily):
    """[起点][段] 的 (天数, 收益和, 平方和, 对数收益和, 段内最大回撤)，以及全期最大回撤。"""
    out = np.zeros((len(daily), len(BLOCKS), 4))
    drop = []
    for p, x in enumerate(daily):
        for k, (a, z) in enumerate(zip(CUTS, CUTS[1:])):
            y = x[max(a, FIRST + 1):z]
            out[p, k] = len(y), y.sum(), (y ** 2).sum(), np.log1p(y).sum()
        curve = np.cumprod(1 + x[FIRST + 1:])
        drop.append((curve / np.maximum.accumulate(np.concatenate([[1.0], curve]))[1:] - 1).min())
    return out, float(np.mean(drop))


def sharpe(s, blocks):
    """s：[..., 起点, 段, 4]。合并若干段后的夏普，再对起点取平均。"""
    n, total, square = (s[..., blocks, k].sum(-1) for k in range(3))
    mean = total / n
    return (mean / np.sqrt(square / n - mean ** 2) * 252 ** 0.5).mean(-1)


def annual(s, blocks):
    return (np.exp(s[..., blocks, 3].sum(-1) / s[..., blocks, 0].sum(-1) * 252) - 1).mean(-1)


POOLS = {}


def pool_of(name):
    if name not in POOLS:
        POOLS[name] = Pool(b.NDX if name == "ndx" else b.SPX)
    return POOLS[name]


def work(job):
    name, rule, heads, tails = job
    pool = pool_of(name)
    return [((*head, *tail), *summary(daily)) for head in heads for tail, daily in runs(pool, rule, head, tails)]


def search(rule, name="ndx", heads=None, tails=None):
    values = list(GRIDS[rule].values())
    cut = SCORE[rule]
    heads = heads or list(itertools.product(*values[:cut]))
    tails = tails or list(itertools.product(*values[cut:]))
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(work, [(name, rule, heads[i::16], tails) for i in range(16) if heads[i::16]]))
    rows = {k: (s, d) for part in parts for k, s, d in part}
    grid = [(*h, *t) for h in heads for t in tails]
    return grid, np.array([rows[g][0] for g in grid]), np.array([rows[g][1] for g in grid])


def smooth(rule, grid, value):
    """每组参数和它相邻一档的参数取平均：孤零零的高点多半是运气，成片的高地才可信。"""
    axes = [list(v) for v in GRIDS[rule].values()]
    cube = value.reshape([len(a) for a in axes])
    total, count = cube.copy(), np.ones_like(cube)
    for k in range(cube.ndim):
        for step in (1, -1):
            moved = np.roll(cube, step, axis=k)
            mask = np.ones_like(cube)
            edge = [slice(None)] * cube.ndim
            edge[k] = 0 if step == 1 else -1
            mask[tuple(edge)] = 0
            total += moved * mask
            count += mask
    return (total / count).reshape(-1)


def show(rule, params):
    return "、".join(f"{n} {v}" for n, v in zip(GRIDS[rule], params))


def alone(rule, grid, s, drop):
    """每个参数单独的作用：固定它、对其他参数取平均。四段都比现用值好的才算可信。返回按这个标准挑参数的函数。"""
    values = np.array([[str(v) for v in g] for g in grid])
    each, full, year = np.stack([sharpe(s, [k]) for k in range(len(BLOCKS))]), sharpe(s, list(range(len(BLOCKS)))), annual(s, list(range(len(BLOCKS))))
    print("  每个参数单独的作用：平均夏普、年化、回撤 [比现用值好的段数]，* 是现用值")
    for j, (name, options) in enumerate(GRIDS[rule].items()):
        mean = {v: each[:, values[:, j] == str(v)].mean(1) for v in options}
        now, text = mean[DEFAULT[rule][j]], []
        for v in options:
            m = values[:, j] == str(v)
            text.append(f"{'*' if v == DEFAULT[rule][j] else ''}{v} {full[m].mean():.2f} {year[m].mean():.0%} {drop[m].mean():.0%} [{np.sum(mean[v] > now)}]")
        print(f"    {name}：" + "｜".join(text))

    def agree(blocks):
        chosen = list(DEFAULT[rule])
        for j, options in enumerate(GRIDS[rule].values()):
            level = {v: each[np.ix_(blocks, np.flatnonzero(values[:, j] == str(v)))].mean(1) for v in options}
            better = {v: (level[v] - level[DEFAULT[rule][j]]).mean() for v in options if (level[v] > level[DEFAULT[rule][j]]).all()}
            if better:
                chosen[j] = max(better, key=better.get)
        return tuple(chosen)
    return agree


def tune(rule):
    grid, s, drop = search(rule)
    base = grid.index(DEFAULT[rule])
    everything = list(range(len(BLOCKS)))
    print(f"## {b.rules.RULES[rule][0]}：{len(grid)} 组参数，每组 {PHASES} 个起点")
    line = lambda i: f"年化 {annual(s, everything)[i]:.1%} 回撤 {drop[i]:.0%} 夏普 {sharpe(s, everything)[i]:.2f}｜分段夏普 " + " ".join(f"{sharpe(s, [k])[i]:.2f}" for k in everything)
    print(f"  现用：{show(rule, grid[base])}\n    {line(base)}")
    full = sharpe(s, everything)
    print(f"  现用参数的夏普排在前 {np.mean(full > full[base]):.0%}；全部参数的中位数 {np.median(full):.2f}")
    best, flat = int(np.argmax(full)), int(np.argmax(smooth(rule, grid, full)))
    print(f"  事后最好的一组：{show(rule, grid[best])}\n    {line(best)}\n  相邻参数也好的一组：{show(rule, grid[flat])}\n    {line(flat)}")
    print("  没参与挑选的那一段（夏普、年化）：")
    gains = {"单个最好": [], "成片最好": [], "前 20 组平均": []}
    for k in everything:
        rest = [j for j in everything if j != k]
        score = sharpe(s, rest)
        picks = {"单个最好": [int(np.argmax(score))], "成片最好": [int(np.argmax(smooth(rule, grid, score)))], "前 20 组平均": np.argsort(-score)[:20].tolist()}
        out, year = sharpe(s, [k]), annual(s, [k])
        text = []
        for how, chosen in picks.items():
            gains[how].append((out[chosen].mean() - out[base], year[chosen].mean() - year[base]))
            text.append(f"{how} {out[chosen].mean():.2f}、{year[chosen].mean():.1%}")
        print(f"    {BLOCKS[k]}：现用 {out[base]:.2f}、{year[base]:.1%}｜" + "｜".join(text) + f"（{show(rule, grid[picks['成片最好'][0]])}）")
    for how, g in gains.items():
        g = np.array(g)
        print(f"  {how}：比现用平均 夏普 {g[:, 0].mean():+.2f}、年化 {g[:, 1].mean() * 100:+.1f} 点，4 段里赢 {np.sum(g[:, 0] > 0)} 段")
    agree = alone(rule, grid, s, drop)
    print(f"  四段都支持的改动：{show(rule, agree(everything))}")
    left = []
    for k in everything:
        i = grid.index(agree([j for j in everything if j != k]))
        left.append((sharpe(s, [k])[i] - sharpe(s, [k])[base], annual(s, [k])[i] - annual(s, [k])[base]))
    print(f"  用同样的标准只看另外 3 段来挑，放到留出的一段：夏普平均 {np.mean([x[0] for x in left]):+.2f}、年化 {np.mean([x[1] for x in left]) * 100:+.1f} 点")
    order = pd.Series(sharpe(s, [0, 1])).rank().corr(pd.Series(sharpe(s, [2, 3])).rank())
    print(f"  前后两半的参数排名相关系数 {order:.2f}")
    cut = SCORE[rule]
    for title, i in (("现用", base), ("成片最好", flat), ("事后最好", best)):
        g = grid[i]
        _, t, d = search(rule, "spx", [g[:cut]], [g[cut:]])
        print(f"  放到标普 500，{title}：年化 {annual(t, everything)[0]:.1%} 回撤 {d[0]:.0%} 夏普 {sharpe(t, everything)[0]:.2f}｜分段 " + " ".join(f"{sharpe(t, [k])[0]:.2f}" for k in everything))
    pd.to_pickle((grid, s, drop), b.CACHE / f"tune_{rule}.pkl")


DECADES = [("1990", "2000"), ("2000", "2011"), ("2011", "2030")]


def one(name, rule, g):
    """一组参数在一个股票池里的结果：(四个起点平均的每日收益, 说明)。"""
    daily = next(runs(pool_of(name), rule, g[:SCORE[rule]], [g[SCORE[rule]:]]))[1]
    s, d = summary(daily)
    s = s[None]
    return np.stack(daily), f"年化 {annual(s, [0, 1, 2, 3])[0]:.1%} 回撤 {d:.0%} 夏普 {sharpe(s, [0, 1, 2, 3])[0]:.2f}（" + " ".join(f"{sharpe(s, [k])[0]:.2f}" for k in range(4)) + "）"


def size():
    """买几只：追强从 3 只到 20 只；以及买回调调好以后和追强 15 只有多像。"""
    month = lambda x: pd.Series(x.mean(0)[FIRST + 1:], DAYS[FIRST + 1:]).groupby([d[:7] for d in DAYS[FIRST + 1:]]).sum()
    for name, title in (("ndx", "纳指 100"), ("spx", "标普 500")):
        print(f"## {title}")
        base = month(one(name, "strong", DEFAULT["strong"])[0])
        for n in (3, 5, 7, 10, 15, 20):
            daily, text = one(name, "strong", (126, 0, n, 1, 1))
            gap = month(daily) - base
            print(f"  追强 {n} 只：{text}" + ("" if n == 10 else f"　比 10 只每月 {gap.mean():+.2%}，t {gap.mean() / gap.std() * len(gap) ** 0.5:.1f}"))
        old, new = one(name, "dip", DEFAULT["dip"]), one(name, "dip", (126, 0.2, 14, 15, 2, 1))
        fifteen = month(one(name, "strong", (126, 0, 15, 1, 1))[0])
        print(f"  买回调 现用：{old[1]}\n  买回调 前 20%、15 只：{new[1]}　和追强 15 只的月收益相关系数 {month(new[0]).corr(fifteen):.3f}（现用的是 {month(old[0]).corr(fifteen):.3f}）")


def mix():
    """四条规则的比例，加上现用的减仓规则。"""
    import regime
    q, _, vix, _ = regime.load()
    danger = ((q < q.rolling(200).mean()) & (vix > 20) & (vix <= 30)).astype(float).shift(2).fillna(0).reindex(DAYS, method="ffill").fillna(0).values
    cost = COST * np.abs(np.diff(danger, prepend=0))
    names = ["steady", "strong", "dip", "hot"]
    weights = np.array([w for w in itertools.product(range(11), repeat=4) if sum(w) == 10]) / 10
    now = int(np.flatnonzero((weights == [0.5, 0, 0, 0.5]).all(1))[0])
    tuned = {"steady": (126, 63, 0.5, 15, 1, 2), "strong": (126, 0, 5, 1, 1), "dip": (126, 0.2, 14, 15, 2, 1), "hot": (21, 10, 1, 1, "按成交额的平方根", 126)}
    for title, params in (("现用参数", DEFAULT), ("各条规则都换成调过的参数", tuned)):
        x = np.stack([one("ndx", k, params[k])[0] for k in names])
        got = [summary(np.tensordot(w, x, 1) * (1 - danger) - cost) for w in weights]
        s, drop = np.array([g[0] for g in got]), np.array([g[1] for g in got])
        score = sharpe(s, [0, 1, 2, 3])
        line = lambda i: f"年化 {annual(s, [0, 1, 2, 3])[i]:.1%} 回撤 {drop[i]:.0%} 夏普 {score[i]:.2f}"
        print(f"## {title}，{len(weights)} 种比例\n  求稳、追热各一半：{line(now)}，夏普排在前 {np.mean(score > score[now]):.0%}")
        for i in np.argsort(-score)[:3]:
            print("  " + "、".join(f"{b.rules.RULES[k][0]} {v:.0%}" for k, v in zip(names, weights[i]) if v) + f"：{line(i)}")
        left = []
        for k in range(4):
            top = np.argsort(-sharpe(s, [j for j in range(4) if j != k]))[:28]
            t = summary(np.tensordot(weights[top].mean(0), x, 1) * (1 - danger) - cost)[0][None]
            left.append(sharpe(t, [k])[0] - sharpe(s, [k])[now])
        print(f"  只看另外 3 段挑比例，放到留出的一段，比各一半：夏普平均 {np.mean(left):+.2f}")


def timing():
    """减仓规则的参数：均线、VIX 下限和上限、减到多少。1990 年以来的 QQQ 和 SPY，按年代留出检验。"""
    import regime
    q, s, vix, cash = regime.load()
    plans = [p for p in itertools.product((100, 150, 200, 250), (0, 15, 18, 20, 22, 25), (25, 28, 30, 35, 40, 999), (0, 0.5)) if p[1] < p[2]]
    spans = [(q.index >= a) & (q.index < z) for a, z in DECADES]
    table, extra = [], []
    for n, low, high, floor in plans:
        flag = ((q < q.rolling(n).mean()) & (vix > low) & (vix <= high)).astype(float).shift(2).fillna(0)
        w = (1 - (1 - floor) * flag).values
        row = [regime.stats(regime.play(x.pct_change().fillna(0).values, cash.values, w)[m], cash.values[m])[:3, 0] for x in (q, s) for m in spans]
        table.append(row)
    t = np.array(table)  # [参数, QQQ 三个年代加 SPY 三个年代, (年化, 回撤, 夏普)]
    none = np.array([regime.stats(regime.play(x.pct_change().fillna(0).values, cash.values, np.ones(len(q)))[m], cash.values[m])[:3, 0] for x in (q, s) for m in spans])
    base = plans.index((200, 20, 30, 0))
    gain = t[:, :, 2] - none[:, 2]
    title = lambda p: f"{p[0]} 日线、VIX {p[1]}～{'不限' if p[2] == 999 else p[2]}、减到 {p[3]:.0%}"
    line = lambda i: f"夏普 {t[i, :, 2].mean():.2f}（QQQ {' '.join(f'{v:.2f}' for v in t[i, :3, 2])}，SPY {' '.join(f'{v:.2f}' for v in t[i, 3:, 2])}） 平均年化 {t[i, :, 0].mean():.1%} 平均回撤 {t[i, :, 1].mean():.0%}，六段赢 {np.sum(gain[i] > 0)}"
    print(f"## 减仓规则：{len(plans)} 组参数\n  不减仓：夏普 {none[:, 2].mean():.2f} 平均年化 {none[:, 0].mean():.1%} 平均回撤 {none[:, 1].mean():.0%}\n  现用：{title(plans[base])}　{line(base)}")
    score = t[:, :, 2].mean(1)
    print(f"  现用排在前 {np.mean(score > score[base]):.0%}")
    for i in np.argsort(-score)[:5]:
        print(f"  {title(plans[i])}　{line(i)}")
    grid = np.array(plans, float)
    for k, name in enumerate(("均线", "VIX 下限", "VIX 上限", "减到")):
        print(f"  {name}：" + "｜".join(f"{v:g} {gain[grid[:, k] == v].mean():+.3f}" for v in sorted(set(grid[:, k]))))
    for k, (a, z) in enumerate(DECADES):
        rest = [c for c in range(6) if c % 3 != k]
        i = int(np.argmax(t[:, rest, 2].mean(1)))
        print(f"  留出 {a}–{z}：挑出 {title(plans[i])}，夏普 {t[i, [k, k + 3], 2].mean():.2f}；现用 {t[base, [k, k + 3], 2].mean():.2f}；不减仓 {none[[k, k + 3], 2].mean():.2f}")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        {"timing": timing, "size": size, "mix": mix}.get(name, lambda: tune(name))()
