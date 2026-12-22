"""美债收益率和标普、纳指期货对美股的影响。用法：python research/macro.py（先运行 data.py）

期货没有免费的长期行情，用两种替代：SPY、QQQ 的隔夜跳空（基本反映夜盘期货），和 CFTC 每周期货持仓。
可用时间：收益率次日才公布，推迟一天；CFTC 周二的数据周五公布，按报告日后 6 天起使用。信号之后再隔一天成交。
"""
import csv
import json
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from data import CACHE

TABLES, _ = pd.read_pickle(CACHE / "clean.pkl")
R = TABLES["returns"]
DAYS = R.index
LIVE = ["AAPL", "NVDA", "TSLA", "MSFT", "GOOGL", "SPY", "QQQ"]
FIRST, SPLIT, COST, FUNDING = int(np.searchsorted(DAYS, "2011-02")), "2019", 0.0007, 0.04
GAPS = np.diff(pd.to_datetime(DAYS).values).astype("timedelta64[D]").astype(int)
CONTRACTS = {"标普期货": "13874A", "纳指期货": "209742", "10 年美债期货": "043602"}


def cached(name, url):
    path = CACHE / name
    if not path.exists():
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    return path.read_text()


def fred(series):
    text = cached(f"{series}.csv", f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd=2009-01-01")
    values = {r[0]: float(r[1]) for r in list(csv.reader(text.splitlines()))[1:] if r[1] not in ("", ".")}
    return pd.Series(values).reindex(sorted(set(values) | set(DAYS))).ffill().reindex(DAYS)


def positioning(code):
    """杠杆基金和资产管理公司的净持仓占总持仓比例，换算成过去一年的分位。"""
    query = urllib.parse.urlencode({"$where": f"cftc_contract_market_code='{code}'", "$limit": 5000,
                                    "$order": "report_date_as_yyyy_mm_dd"})
    rows = json.loads(cached(f"cftc_{code}.json", "https://publicreporting.cftc.gov/resource/gpe5-46if.json?" + query))
    out = {}
    for who in ("lev_money", "asset_mgr"):
        net = pd.Series({(pd.Timestamp(r["report_date_as_yyyy_mm_dd"]) + pd.Timedelta(days=6)).strftime("%Y-%m-%d"):
                         (float(r[who + "_positions_long"]) - float(r[who + "_positions_short"])) / float(r["open_interest_all"]) for r in rows})
        rank = net.rolling(52).rank(pct=True)
        out[who] = rank.reindex(sorted(set(rank.index) | set(DAYS))).ffill(limit=10).reindex(DAYS)
    return out


def t_value(x, base, lag=20):
    """重叠样本用 Newey-West 修正。x 是信号日的收益，base 是全部日期的收益。"""
    y, flag = base.dropna(), x
    flag = flag.reindex(y.index).fillna(False).astype(float)
    a = np.column_stack([np.ones(len(y)), flag])
    inverse = np.linalg.inv(a.T @ a)
    coefficient = inverse @ a.T @ y.values
    u = a * (y.values - a @ coefficient)[:, None]
    s = u.T @ u
    for k in range(1, lag + 1):
        g = u[k:].T @ u[:-k]
        s += (1 - k / (lag + 1)) * (g + g.T)
    return coefficient[1] / (inverse @ s @ inverse)[1, 1] ** 0.5


def strategy(scale=None):
    """现用规则：每月买半年涨幅前三，下跌的不买；scale 为每天的仓位比例。"""
    r = R[LIVE].fillna(0).values
    index = (1 + R[LIVE].fillna(0)).cumprod().where(TABLES["price"][LIVE].notna())
    momentum = (index / index.shift(126) - 1).values
    listed = (TABLES["price"][LIVE].notna().rolling(253).sum() >= 250).values
    size = np.ones(len(DAYS)) if scale is None else scale.fillna(1).values
    weights, base, equity, last = np.zeros(7), np.zeros(7), [1.0], None
    for t in range(FIRST, len(DAYS) - 1):
        month, change = DAYS[t][:7] != DAYS[t - 1][:7], size[t - 1] != last
        paid = 0.0
        if month:
            x = np.where(listed[t - 1] & ~np.isnan(momentum[t - 1]), momentum[t - 1], -9)
            base = np.zeros(7)
            base[[i for i in np.argsort(-x)[:3] if x[i] > 0]] = 1 / 3
        if month or change:
            target = base * size[t - 1]
            paid, weights, last = COST * np.abs(target - weights).sum(), target, size[t - 1]
        gain = (weights * r[t + 1]).sum() - weights.sum() * FUNDING * GAPS[t] / 365 - paid
        equity.append(equity[-1] * (1 + gain))
        weights = weights * (1 + r[t + 1]) / (1 + gain)
    return pd.Series(equity[1:], DAYS[FIRST + 1:])


def measure(c):
    d = c.pct_change().dropna()
    annual = lambda x: (x.iloc[-1] / x.iloc[0]) ** (252 / (len(x) - 1)) - 1
    return (f"年化 {annual(c):6.1%} 回撤 {(c / c.cummax() - 1).min():6.1%} 夏普 {d.mean() / d.std() * 252 ** 0.5:.2f}"
            f" | 前段 {annual(c[c.index < SPLIT]):6.1%} 后段 {annual(c[c.index >= '2018-12-31']):6.1%}")


def main():
    ten, two, real = fred("DGS10"), fred("DGS2"), fred("DFII10")
    print("## 1. 同一天的影响：10 年期收益率上升 0.1 个百分点时的平均涨跌，以及和 QQQ 的联动")
    move = ten.diff()
    for a, b in (("2011-02", "2019"), ("2019", "2022"), ("2022", "2027")):
        m = (DAYS >= a) & (DAYS < b)
        line = [f"{a[:4]}–{int(b[:4]) - 1}", f"收益率与 QQQ 相关 {move[m].corr(R.QQQ[m]):+.2f}"]
        for s in LIVE:
            y, x = R[s][m], move[m]
            ok = y.notna() & x.notna()
            line.append(f"{s} {np.polyfit(x[ok], y[ok], 1)[0] / 10:+.2%}")
        print("  ", "  ".join(line))
    m = DAYS >= "2019"
    print("   2019 起对 QQQ 的倍数（QQQ 涨 1% 时）", {s: round(float(R[s][m].cov(R.QQQ[m]) / R.QQQ[m].var()), 2) for s in LIVE[:5]})

    print("\n## 2. 隔夜（期货）和盘中")
    inside = TABLES["intraday"][LIVE]
    night = (1 + R[LIVE]) / (1 + inside) - 1
    for s in ("SPY", "QQQ"):
        for half, m in (("前段", (DAYS >= "2011-02") & (DAYS < SPLIT)), ("后段", DAYS >= SPLIT)):
            total = lambda x: (1 + x[m].fillna(0)).prod() ** (252 / m.sum()) - 1
            print(f"   {s} {half} 只拿隔夜 {total(night[s]):6.1%} 只拿盘中 {total(inside[s]):6.1%}  隔夜与盘中相关 {night[s][m].corr(inside[s][m]):+.2f}")
    stocks = inside[LIVE[:5]].mean(axis=1)
    for low, high in ((-1, -0.01), (-0.01, -0.003), (-0.003, 0.003), (0.003, 0.01), (0.01, 1)):
        g = night.QQQ
        row = []
        for m in ((DAYS >= "2011-02") & (DAYS < SPLIT), DAYS >= SPLIT):
            f = (g > low) & (g <= high) & m
            row.append(f"{int(f.sum())} 次：QQQ 盘中 {inside.QQQ[f].mean():+.2%}（t {inside.QQQ[f].mean() / inside.QQQ[f].std() * f.sum() ** 0.5:+.1f}），5 只个股 {stocks[f].mean():+.2%}")
        print(f"   QQQ 跳空 {max(low, -9):.1%}～{high:.1%}", " | ".join(row))

    print("\n## 3. 预测之后 20 个交易日")
    y10, y2, tips = ten.shift(1), two.shift(1), real.shift(1)
    signals = {
        "10 年收益率 20 天升 0.25 以上": y10.diff(20) >= 0.25, "10 年收益率 20 天降 0.25 以上": y10.diff(20) <= -0.25,
        "10 年收益率高于 200 日均值": y10 > y10.rolling(200).mean(), "实际利率 20 天升 0.25 以上": tips.diff(20) >= 0.25,
        "2 年高于 10 年（倒挂）": y2 > y10,
    }
    for name, code in CONTRACTS.items():
        for who, label in (("lev_money", "杠杆基金"), ("asset_mgr", "资管公司")):
            rank = positioning(code)[who]
            signals[f"{name}：{label}偏多（前 20%）"], signals[f"{name}：{label}偏空（后 20%）"] = rank >= 0.8, rank <= 0.2
    index = (1 + R[["SPY", "QQQ"]].fillna(0)).cumprod()
    ahead = (index.shift(-21) / index.shift(-1) - 1).iloc[FIRST:]
    print("   平时", {s: f"{ahead[s].mean():.2%}" for s in ahead})
    for name, flag in signals.items():
        flag = flag.iloc[FIRST:]
        text = [f"{name:<22} {flag.mean():4.0%} 的日子"]
        for s in ("SPY", "QQQ"):
            y = ahead[s]
            gap = lambda m: y[flag & m].mean() - y[m].mean()
            text.append(f"{s} 比平时 前 {gap(y.index < SPLIT):+.2%} 后 {gap(y.index >= SPLIT):+.2%} t {t_value(flag, y):+.1f}")
        print("  ", " | ".join(text))

    print("\n## 4. 加进现用规则：信号出现时仓位减半")
    print(f"   {'现用规则':<24}", measure(strategy()))
    for name, flag in signals.items():
        print(f"   {name:<24}", measure(strategy(1 - 0.5 * flag.astype(float))))
    print(f"   {'一直用同样的七成半仓位':<24}", measure(strategy(pd.Series(0.75, DAYS))))


if __name__ == "__main__":
    main()
