"""大盘强弱和恐慌指数高低时，该放多少仓位。用法：python research/regime.py（先运行 buypoints.py、allocation.py）

只用股票和现金。强弱：QQQ 收盘在 200 日线上或下；恐慌：VIX 低于 20、20～30、高于 30。收盘出信号，隔一天收盘换仓，单边成本 0.07%，现金按 3 个月国债计息。
仓位规则只用 1990–2010 年的 QQQ 挑，再看 2011 年以后的 QQQ、SPY 和“求稳加追热各一半”。
"""
import itertools
import warnings

import numpy as np
import pandas as pd

import allocation as al
import borrowed as b
from buypoints import chain, tencent
from oil import fred

warnings.filterwarnings("ignore")
CELLS = ["强、VIX<20", "强、20～30", "强、>30", "弱、VIX<20", "弱、20～30", "弱、>30"]


def load():
    q = chain(fred("NASDAQ100"), tencent("usQQQ.OQ", 2010))
    s = chain(tencent("us.INX", 1986), tencent("usSPY.AM", 1993)).reindex(q.index).ffill()
    cash = (fred("DTB3").reindex(q.index).ffill() / 100 / 252).fillna(0)
    return q, s, fred("VIXCLS").reindex(q.index).ffill(limit=5), cash


def align(x, days):
    """QQQ 的数据源缺两天，把缺的日子并到下一天。"""
    curve = (1 + x).cumprod().reindex(days[days >= x.index[0]], method="ffill")
    return curve / curve.shift(1).fillna(1) - 1


def play(r, cash, weight):
    """weight：[天] 或 [天, 组合]，已经错开执行时间。"""
    w = weight if weight.ndim == 2 else weight[:, None]
    turn = np.abs(np.diff(w, axis=0, prepend=w[:1]))
    return w * r[:, None] + (1 - w) * cash[:, None] - turn * b.COST


def stats(x, cash):
    return al.measure(x, cash)


def text(m):
    return f"年化 {m[0]:5.1%} 回撤 {m[1]:4.0%} 夏普 {m[2]:.2f}"


def later(flag):
    return flag.astype(float).shift(2).bfill().values


def main():
    q, s, vix, cash = load()
    days, line = q.index, q.rolling(200).mean()
    weak = q < line
    cell = pd.Series(np.where(weak, 3, 0) + np.select([vix < 20, vix <= 30], [0, 1], 2), days)
    good = vix.notna() & line.notna() & (days >= "1990-01-02")
    rq, rs = q.pct_change().fillna(0), s.pct_change().fillna(0)
    spans = {"1990–2010": (days >= "1990-01-02") & (days < "2011"), "2011 至今": days >= "2011"}

    al.TABLES = al.tables()
    mine = {"求稳加追热": np.array([0, .5, 0, .5, 0, 0, 0, 0])[:, None], "四条等分": np.array([.25] * 4 + [0] * 4)[:, None]}
    own = {k: [align(pd.Series(al.paths(t, w)[:, 0].astype(float), al.DAYS), days) for t in al.TABLES] for k, w in mine.items()}

    print("## 现在", days[-1], f"QQQ 离 200 日线 {q.iloc[-1] / line.iloc[-1] - 1:+.1%}，VIX {vix.iloc[-1]:.0f} →", CELLS[int(cell.iloc[-1])])
    print("\n## 六种状态之后的 QQQ（占比｜之后 1 个月、3 个月、1 年平均收益，1 年上涨比例）")
    for name, span in {"1990–2010": spans["1990–2010"], "2011 至今": spans["2011 至今"]}.items():
        for k, c in [*enumerate(CELLS), (-1, "任何一天")]:
            m = good & span & ((cell == k) | (k < 0))
            f = {h: (q.shift(-h - 1) / q.shift(-1) - 1)[m].dropna() for h in (21, 63, 252)}
            mix = np.mean([(x.add(1).cumprod().pipe(lambda e: e.shift(-64) / e.shift(-1) - 1)).reindex(days)[m].mean() for x in own["求稳加追热"]]) if name[0] == "2" and "2011" in name else np.nan
            print(f"  {name} {c}：{m.sum() / (good & span).sum():4.0%}｜{f[21].mean():+.1%} {f[63].mean():+.1%} {f[252].mean():+.1%} 涨 {np.mean(f[252] > 0):.0%}" + (f"｜求稳加追热 3 个月 {mix:+.1%}" if mix == mix else ""))

    off = q / q.rolling(252, min_periods=200).max() - 1
    tlt = fred("DGS10").reindex(days).ffill()
    gold = b.pd.read_pickle(b.CACHE / "gold.pkl").reindex(days) if (b.CACHE / "gold.pkl").exists() else None
    one = {
        "一直满仓": pd.Series(False, days), "跌破 200 日线": weak, "跌破 100 日线": q < q.rolling(100).mean(), "50 日线低于 200 日线": q.rolling(50).mean() < line,
        "半年涨幅为负": q < q.shift(126), "离高点跌 10% 以上": off <= -0.10, "高于 200 日线 15% 以上（过热）": q > line * 1.15,
        "VIX 高于 20": vix > 20, "VIX 高于 25": vix > 25, "VIX 高于 30": vix > 30, "VIX 低于 15（太平静）": vix < 15,
        "跌破 200 日线，但 VIX 高于 30 时不减": weak & ~(vix > 30), "跌破 200 日线且 VIX 高于 20": weak & (vix > 20), "跌破 200 日线且 VIX 低于 30、高于 20": weak & (vix > 20) & (vix <= 30),
        "10 年美债利率 3 个月升 0.5 点以上（参考）": tlt - tlt.shift(63) > 0.5,
    }
    if gold is not None:
        one["黄金 3 个月跑赢 QQQ 10% 以上（参考）"] = gold / gold.shift(63) - q / q.shift(63) > 0.10
    print("\n## 出现信号时减到半仓、空仓")
    for name, flag in one.items():
        parts = []
        for low in (0.5, 0.0):
            w = 1 - (1 - low) * later(flag.fillna(False))
            row = []
            for r in (rq, rs):
                for span in spans.values():
                    row.append(stats(play(r.values, cash.values, w)[span], cash.values[span])[:, 0])
            at = days >= al.DAYS[0]
            got = np.mean([stats(play(x.values, cash.values[at], w[at]), cash.values[at])[:, 0] for x in own["求稳加追热"]], axis=0)
            parts.append(f"{'半仓' if low else '空仓'} QQQ {row[0][0]:.1%}/{row[0][1]:.0%}/{row[0][2]:.2f} 后 {row[1][0]:.1%}/{row[1][1]:.0%}/{row[1][2]:.2f} SPY {row[2][2]:.2f} 后 {row[3][2]:.2f} 求稳加追热 {got[0]:.1%}/{got[1]:.0%}/{got[2]:.2f}")
            if name == "一直满仓":
                break
        print(f"  {name}（{flag[good].mean():.0%} 时间）\n     " + "\n     ".join(parts))

    print("\n## 六种状态各放 0、25%、50%、75%、100%，共 15,625 种；只用 1990–2010 年的 QQQ 挑")
    grid = np.array(list(itertools.product((0, .25, .5, .75, 1), repeat=6))).T
    place = later(cell).astype(int)
    span = spans["1990–2010"]
    early = np.concatenate([stats(play(rq.values[span], cash.values[span], grid[place[span]][:, i:i + 1000]), cash.values[span]) for i in range(0, grid.shape[1], 1000)], axis=1)
    for limit in (0.25, 0.35, 0.50):
        ok = np.flatnonzero(early[1] >= -limit)
        top = ok[np.argsort(-early[0, ok])[:50]]
        for title, w in (("第一名", grid[:, top[0]]), ("前 50 名平均", grid[:, top].mean(1))):
            report(title + f"（回撤不超过 {limit:.0%}）", w, place, days, spans, rq, rs, cash, own)
    top = np.argsort(-early[2])[:50]
    report("夏普前 50 名平均", grid[:, top].mean(1), place, days, spans, rq, rs, cash, own)
    for title, w in {"一直满仓": [1] * 6, "跌破就半仓": [1, 1, 1, .5, .5, .5], "跌破就空仓": [1, 1, 1, 0, 0, 0], "跌破半仓，恐慌时满仓": [1, 1, 1, .5, .5, 1], "跌破空仓，恐慌时半仓": [1, 1, 1, 0, 0, .5], "跌破 75%": [1, 1, 1, .75, .75, .75],
                     "强时满仓，弱时 50%，弱且恐慌 25%": [1, 1, 1, .5, .5, .25]}.items():
        report(title, np.array(w, float), place, days, spans, rq, rs, cash, own)
    deploy(q, cash, cell, good, spans)
    stress(q, vix, days, spans, rq, rs, cash, own)


def deploy(q, cash, cell, good, spans):
    """有一整笔钱：一次买入，还是分 6 个月、每月一份。比较一年后的结果。"""
    grow = (1 + cash).cumprod()
    lump = q.shift(-253) / q.shift(-1)
    parts = sum(grow.shift(-1 - 21 * k) / grow.shift(-1) * q.shift(-253) / q.shift(-1 - 21 * k) for k in range(6)) / 6
    print("\n## 建仓：一次买入还是分 6 个月，一年后的平均收益")
    for name, span in spans.items():
        for k, c in enumerate(CELLS):
            m = good & span & (cell == k) & lump.notna() & parts.notna()
            starts = pd.Series(m).astype(int).diff().eq(1).sum()
            print(f"  {name} {c}（{starts} 段）：一次 {lump[m].mean() - 1:+.1%} 最差一成 {lump[m].quantile(0.1) - 1:+.0%}｜分批 {parts[m].mean() - 1:+.1%} 最差一成 {parts[m].quantile(0.1) - 1:+.0%}｜分批更好 {np.mean(parts[m] > lump[m]):.0%}")


def stress(q, vix, days, spans, rq, rs, cash, own):
    """大盘弱、VIX 在中间档时减仓：换均线、换 VIX 界线、换执行快慢。"""
    print("\n## 只在“大盘弱、VIX 中等”时空仓：换参数（QQQ 1990–2010、2011 至今；SPY 同；求稳加追热）")
    at, base = days >= al.DAYS[0], None
    for n, low, high, wait in ((200, 0, 999, 2), (200, 20, 30, 2), (150, 20, 30, 2), (250, 20, 30, 2), (100, 20, 30, 2), (200, 18, 30, 2), (200, 22, 30, 2), (200, 20, 27, 2), (200, 20, 35, 2), (200, 20, 40, 2), (200, 0, 30, 2), (200, 20, 30, 1), (200, 20, 30, 3), (200, 20, 30, 5)):
        flag = ((q < q.rolling(n).mean()) & (vix > low) & (vix <= high)).astype(float)
        w = 1 - flag.shift(wait).bfill().values
        row = [stats(play(r.values, cash.values, w)[span], cash.values[span])[:, 0] for r in (rq, rs) for span in spans.values()]
        m = np.mean([stats(play(x.values, cash.values[at], w[at]), cash.values[at])[:, 0] for x in own["求稳加追热"]], axis=0)
        print(f"  {n} 日线、VIX {low}～{high}、晚 {wait - 1} 天：" + "｜".join(f"{x[0]:.1%}/{x[1]:.0%}/{x[2]:.2f}" for x in (*row, m)) + f"｜每年换 {np.abs(np.diff(w)).sum() / (len(w) / 252):.1f} 次")
    flag = ((q < q.rolling(200).mean()) & (vix > 20) & (vix <= 30)).astype(float).shift(2).fillna(0).values
    rng = np.random.default_rng(1)
    for name, r in (("QQQ", rq), ("SPY", rs)):
        for label, span in spans.items():
            f, x, c = flag[span], r.values[span], cash.values[span]
            real = stats(play(x, c, 1 - f), c)[2, 0]
            moved = np.array([1 - np.roll(f, k) for k in rng.integers(60, len(f) - 60, 1000)]).T
            print(f"  把空仓日期随机平移，{name} {label} 夏普不低于实际的比例 {np.mean(stats(play(x, c, moved), c)[2] >= real):.0%}")
    y = pd.Series(play(rq.values, cash.values, 1 - flag)[:, 0], days)
    print("  逐段 QQQ 持有 / 规则：" + " ".join(f"{t} {(1 + rq[a:z]).prod() - 1:.0%}/{(1 + y[a:z]).prod() - 1:.0%}" for t, a, z in (("2000", "2000-01", "2001-01"), ("2001", "2001-01", "2002-01"), ("2002", "2002-01", "2003-01"), ("2008", "2008-01", "2009-01"), ("2011", "2011-01", "2012-01"), ("2018", "2018-01", "2019-01"), ("2020", "2020-01", "2021-01"), ("2022", "2022-01", "2023-01"), ("2025", "2025-01", "2026-01"), ("2026", "2026-01", "2027-01"))))


def report(title, w, place, days, spans, rq, rs, cash, own):
    weight, out = w[place], []
    for r in (rq, rs):
        for span in spans.values():
            m = stats(play(r.values, cash.values, weight)[span], cash.values[span])[:, 0]
            out.append(f"{m[0]:.1%}/{m[1]:.0%}/{m[2]:.2f}")
    at = days >= al.DAYS[0]
    for k, xs in own.items():
        m = np.mean([stats(play(x.values, cash.values[at], weight[at]), cash.values[at])[:, 0] for x in xs], axis=0)
        flat = np.mean([stats(play(x.values, cash.values[at], np.full(at.sum(), weight[at].mean())), cash.values[at])[:, 0] for x in xs], axis=0)
        out.append(f"{k} {m[0]:.1%}/{m[1]:.0%}/{m[2]:.2f}（固定 {weight[at].mean():.0%} 仓位 {flat[0]:.1%}/{flat[1]:.0%}/{flat[2]:.2f}）")
    print(f"  {title}：强 {w[0]:.0%} {w[1]:.0%} {w[2]:.0%} 弱 {w[3]:.0%} {w[4]:.0%} {w[5]:.0%}\n     QQQ {out[0]} 后 {out[1]}｜SPY {out[2]} 后 {out[3]}｜" + "｜".join(out[4:]))


if __name__ == "__main__":
    main()
