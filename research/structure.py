"""不猜个股涨跌的三个问题：长期趋势离场、跨资产搭配、四条规则和大盘有多像。用法：python research/structure.py（先运行 borrowed.py）

趋势离场：收盘低于 200 日均线就空仓，隔一天执行，单边成本 0.07%，空仓不计利息。指数都不含股息。
"""
import json
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import data
import rules as past
from data import CACHE
from oil import fred

warnings.filterwarnings("ignore")
FUNDS = {"GLD": "usGLD.AM", "IEF": "usIEF.OQ"}


def csi300():
    out = {}
    for year in range(2005, 2027):
        url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000300,day,{year}-01-01,{year}-12-31,400,qfq"
        rows = json.load(urllib.request.urlopen(url, timeout=30))["data"]["sh000300"].get("day", [])
        out.update({x[0]: float(x[2]) for x in rows})
    return pd.Series(out).sort_index()


def show(x, year=252):
    e = (1 + x).cumprod()
    return f"年化 {e.iloc[-1] ** (year / len(x)) - 1:6.1%} 回撤 {(e / e.cummax() - 1).min():5.0%} 夏普 {x.mean() / x.std() * year ** 0.5:.2f}"


def above(price, n=200):
    return (price > price.rolling(n).mean()).astype(float).shift(2).fillna(0)


def trend():
    markets = {"纳指综合": (fred("NASDAQCOM"), ["1972", "1986", "2000", "2011", "2030"], 252), "日经 225": (fred("NIKKEI225"), ["1950", "1970", "1990", "2010", "2030"], 252),
               "沪深 300": (csi300(), ["2006", "2016", "2030"], 252), "比特币": (fred("CBBTCUSD"), ["2015-07", "2021", "2030"], 365)}
    print("## 跌破 200 日线就空仓")
    for name, (price, cuts, year) in markets.items():
        r, w = price.pct_change().fillna(0), above(price)
        for k in (1, 2) if name == "纳指综合" else (1,):
            x = r * w * k - (w * k).diff().abs().fillna(0) * 0.0007
            for a, b in zip(cuts, cuts[1:]):
                print(f"  {name} {k} 倍 {a}–{b}：一直持有 {show(r[a:b] * k, year)} | 200 日线 {show(x[a:b], year)}")
    price = markets["纳指综合"][0]
    print(f"  现在纳指综合离 200 日线 {price.iloc[-1] / price.rolling(200).mean().iloc[-1] - 1:+.1%}（{price.index[-1]}）")
    return above(price)


def mixes(line):
    data.UNIVERSE["code"].update(FUNDS)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(data.fetch, [(k, s, i) for k in ("qfq", "hfq") for s in FUNDS for i in range(len(data.WINDOWS))]))
    days = data.load("qfq", "SPY").index
    r = pd.DataFrame({s: data.clean(s, days)["returns"] for s in FUNDS}).reindex(days)
    r["QQQ"] = pd.read_pickle(CACHE / "clean.pkl")[0]["returns"].QQQ
    stocks, price = pd.read_pickle(CACHE / "indexes.pkl")
    curves, _ = past.run(stocks, price)
    curves["hot"] = past.hot(stocks, price)
    for k in past.rules.RULES:
        r[k] = pd.Series(curves[k]).pct_change().reindex(days)
    r = r["2011-02":].fillna(0)
    month = (1 + r).groupby(r.index.str[:7]).prod() - 1
    print("\n## 四条规则和 QQQ 的关系（月收益回归）")
    for k, (name, _) in past.rules.RULES.items():
        x = np.column_stack([np.ones(len(month)), month.QQQ])
        b, *_ = np.linalg.lstsq(x, month[k].values, rcond=None)
        u = month[k].values - x @ b
        se = (np.linalg.inv(x.T @ x)[0, 0] * (u @ u) / (len(month) - 2)) ** 0.5
        print(f"  {name}：相关 {month[k].corr(month.QQQ):.2f}，大盘涨跌 1% 它动 {b[1]:.2f}%，扣除大盘后每年 {b[0] * 12:+.1%}（t {b[0] / se:.1f}）")
    four, safe = r[list(past.rules.RULES)].mean(axis=1), 0.2 * r.GLD + 0.2 * r.IEF
    t = line.reindex(r.index).ffill()
    print("\n## 搭配黄金和国债（每天回到原比例，未扣再平衡成本）")
    for name, x in {"QQQ": r.QQQ, "四条规则": four, "四条规则 60、黄金 20、国债 20": 0.6 * four + safe, "同上，股票一半跟随 200 日线": 0.6 * four * (0.5 + 0.5 * t) + safe,
                    "QQQ 60、黄金 20、国债 20": 0.6 * r.QQQ + safe}.items():
        print(f"  {name}：{show(x)} | 2011–2018 {show(x[:'2019'])} | 2019 起 {show(x['2019':])}")


if __name__ == "__main__":
    mixes(trend())
