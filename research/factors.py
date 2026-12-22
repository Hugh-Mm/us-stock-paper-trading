"""单因子检验：每月初按因子排名，看能否预测当月收益。用法：python research/factors.py"""
import numpy as np
import pandas as pd

from data import CACHE

TABLES, POOLS = pd.read_pickle(CACHE / "clean.pkl")
RETURNS, INTRADAY, PRICE, DOLLARS = (TABLES[k] for k in ("returns", "intraday", "price", "dollars"))
CALENDAR = RETURNS.index
STOCKS = [s for s in RETURNS if s not in ("SPY", "QQQ")]
MONTH_STARTS = [i for i in range(1, len(CALENDAR)) if CALENDAR[i][:7] != CALENDAR[i - 1][:7] and CALENDAR[i] >= "2011-02"]
INDEX = (1 + RETURNS.fillna(0)).cumprod().where(PRICE.notna())
FILLED = INDEX.ffill()
# 当时就能知道的门槛：上市满约一年、股价不低于 5 美元、日成交额中位数不低于 2000 万美元
ELIGIBLE = ((PRICE[STOCKS].notna().rolling(253).sum() >= 250) & (PRICE[STOCKS] >= 5)
            & (DOLLARS[STOCKS].rolling(60).median() >= 2e7))


def factors():
    """每个因子都调整成“越大越看好”。"""
    r, p, spy = RETURNS[STOCKS], INDEX[STOCKS], RETURNS.SPY
    past = lambda k: p / p.shift(k) - 1
    vol = lambda k: r.rolling(k, min_periods=int(k * 0.9)).std()
    mean = lambda x: x.rolling(252, min_periods=226).mean()
    beta = (mean(r.mul(spy, axis=0)) - mean(r).mul(spy.rolling(252).mean(), axis=0)).div(
        spy.rolling(252).var(ddof=0), axis=0)
    residual = (r - beta.shift(1).mul(spy, axis=0)).rolling(231, min_periods=200)
    overnight = (1 + r) / (1 + INTRADAY[STOCKS]) - 1
    half_year = lambda x: np.log1p(x).rolling(126, min_periods=110).sum()
    return {
        "动量 1 个月": past(21), "动量 3 个月": past(63), "动量 6 个月（现用）": past(126), "动量 12 个月": past(252),
        "动量 12 个月，去掉最近 1 个月": p.shift(21) / p.shift(252) - 1,
        "动量 6 个月，去掉最近 1 个月": p.shift(21) / p.shift(126) - 1,
        "动量 6 个月 ÷ 波动率": past(126) / vol(126),
        "剔除大盘后的动量": residual.sum().shift(21) / residual.std().shift(21),
        "接近 52 周高点": p / p.rolling(252, min_periods=240).max(),
        "高于 200 日均线": p / p.rolling(200).mean() - 1,
        "50 日线高于 200 日线": p.rolling(50).mean() / p.rolling(200).mean() - 1,
        "5 日反转": -past(5), "低波动 3 个月": -vol(63), "低贝塔 12 个月": -beta,
        "避开单日暴涨": -r.rolling(21).max(), "隔夜动量 6 个月": half_year(overnight),
        "盘中动量 6 个月": half_year(INTRADAY[STOCKS]),
        "成交额放大": DOLLARS[STOCKS].rolling(21).mean() / DOLLARS[STOCKS].rolling(252, min_periods=240).mean(),
    }


def monthly(pool, factor):
    """用前一日收盘的因子值排名，当天收盘买入，持有到下月初。返回每月 IC 和前 20% 的超额收益。"""
    rows = {}
    for a, b in zip(MONTH_STARTS, MONTH_STARTS[1:] + [len(CALENDAR) - 1]):
        ok = ELIGIBLE[pool].iloc[a - 1] & PRICE[pool].iloc[a].notna()
        x = factor[pool].iloc[a - 1][ok].replace([np.inf, -np.inf], np.nan).dropna()
        if b <= a or len(x) < 15:
            continue
        y = FILLED[x.index].iloc[b] / FILLED[x.index].iloc[a] - 1
        top = x.sort_values().index[-max(3, round(len(x) * 0.2)):]
        rows[CALENDAR[a]] = {"ic": np.corrcoef(x.rank(), y.rank())[0, 1], "excess": y[top].mean() - y.mean()}
    return pd.DataFrame(rows).T


def t_value(x):
    return x.mean() / x.std() * len(x) ** 0.5


def report(name, table):
    early, late = table[table.index < "2019"], table[table.index >= "2019"]
    print(f"{name:<20} IC {table.ic.mean():+.3f} t {t_value(table.ic):+.2f} (前 {early.ic.mean():+.3f} 后 {late.ic.mean():+.3f})"
          f" | 前20%超额 {table.excess.mean() * 12:+.1%}/年 t {t_value(table.excess):+.2f}")


if __name__ == "__main__":
    tested = factors()
    for title, pool in POOLS.items():
        print(f"\n## {title}（{len(pool)} 只）")
        for name, factor in tested.items():
            report(name, monthly(pool, factor))
    momentum, old = tested["动量 6 个月（现用）"], POOLS["large_2011"]
    print("\n## 动量 6 个月，拆开看 OKX 股票池")
    recent = [s for s in POOLS["okx"] if s not in old and PRICE[s].first_valid_index() >= "2011-02"]
    report("也在 2011 大盘股里", monthly([s for s in POOLS["okx"] if s in old], momentum))
    report("2011 年已上市的其余", monthly([s for s in POOLS["okx"] if s not in old and s not in recent], momentum))
    report("2011 年后上市", monthly(recent, momentum))
