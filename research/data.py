"""下载并清洗回测用的日线，结果存到 research/cache/clean.pkl。用法：python research/data.py

腾讯的两套价格都不能单独使用：
- qfq（前复权）：部分股票用减法扣分红，早年价格会变成负数，个别拆股日期也标错。
- hfq：实际是未复权的原始价，拆股日会出现假暴跌。
所以平时用原始价算收益，只在除权日用 qfq 修正；两者差距过大时由 trader/market.py 的 true_move 判断，和实盘是同一段代码。
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from trader.market import true_move  # noqa: E402

CACHE = HERE / "cache"
URL = "https://web.ifzq.gtimg.cn/appstock/app/usfqkline/get"
END = "2026-12-21"
WINDOWS = [("2010-01-01", "2013-06-30"), ("2013-07-01", "2016-12-31"), ("2017-01-01", "2020-06-30"),
           ("2020-07-01", "2023-12-31"), ("2024-01-01", END)]
UNIVERSE = json.loads((HERE / "universe.json").read_text("utf-8"))


def fetch(job):
    kind, symbol, i = job
    path = CACHE / kind / f"{symbol}_{i}.json"
    if path.exists():
        return
    code, (start, end) = UNIVERSE["code"][symbol], WINDOWS[i]
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"{URL}?param={code},day,{start},{end},1000,{kind}", timeout=20) as r:
                body = json.load(r)
            if body["code"] == 0:
                entry = body["data"].get(code, {}) if isinstance(body["data"], dict) else {}
                rows = entry.get(kind + "day") or entry.get("day") or []
                path.write_text(json.dumps([x[:6] for x in rows if start <= x[0] <= end]))
                return
        except (OSError, ValueError):
            pass
        time.sleep(1 + attempt)
    raise RuntimeError(f"下载失败：{job}")


def load(kind, symbol):
    rows = [x for i in range(len(WINDOWS)) for x in json.loads((CACHE / kind / f"{symbol}_{i}.json").read_text())]
    frame = pd.DataFrame([(x[0], float(x[1]), float(x[2]), float(x[5])) for x in rows],
                         columns=["date", "open", "close", "volume"])
    frame = frame.drop_duplicates("date").set_index("date").sort_index()
    return frame[frame.close != 0]


# 代码后来被另一家公司使用，行情不是当年的成分股，整只不用
WRONG_COMPANY = {"LLL", "VIP", "GENZ"}
# 代码原来属于一只债券基金，复权价里是那只基金的分红
OTHER_DIVIDENDS = {"BNY"}
# 分拆、换股合并、派发另一类股票或巨额特别股息当天的价格跳变，不是涨跌
CORPORATE_ACTIONS = {("NWSA", "2013-07-01"), ("LMCA", "2014-07-24"), ("LMCK", "2016-04-18"), ("CSC", "2015-11-30"),
                     ("GEN", "2020-02-03"), ("PLD", "2011-06-03"), ("EVHC", "2016-12-02"), ("ITT", "2011-11-01"),
                     ("LMCA", "2016-04-18"), ("IR", "2020-03-02"), ("QRTEA", "2020-09-15")}
# 两套价格都没有修正的 1 拆 2。逐个核实过；其余两套价格都大跌的日子是真的暴跌（例如 2023 年的 FRC）
MISSED_SPLITS = {("COHR", "2011-06-27"), ("UA", "2012-07-10"), ("GOOG", "2014-04-03"), ("UA", "2014-04-15"), ("UA", "2016-04-08")}


def add_dividends(plain, a, adjusted, raw):
    """从复权价里找出股息，加进原始收益 plain。a 是复权价的收益。腾讯的复权价有三种情况，逐年判断：

    1. 按比例复权：两种收益只在除息日不同，直接用复权收益。
    2. 减去固定金额：两种价格的差额平时不变，除息日跳变的数值就是股息。
    3. 两种混用：复权价每天的变动是原始价变动的 k 倍。k 用前后各 15 天两种变动之比的中位数估计，除掉以后还明显多出来的就是股息。
    """
    result, before, rare = plain.copy(), raw.close.shift(), 15
    gap, jump = (a - plain).abs(), (raw.close - adjusted.close).shift() - (raw.close - adjusted.close)
    fine = 0.0004 + 0.0125 / adjusted.close.shift().where(adjusted.close.shift() > 0)  # 价格只有两位小数带来的误差
    differs = (gap > fine) | (adjusted.close <= 0) | (adjusted.close.shift() <= 0)
    k = (adjusted.close.diff() / raw.close.diff()).where(plain.abs() > 0.003).rolling(31, center=True, min_periods=8).median()
    extra = (adjusted.close.diff() / k - raw.close.diff()) / before
    noise = extra.abs().rolling(31, center=True, min_periods=8).median()
    odd = k.between(0.01, 2) & (extra < 0.15) & (extra > 0.0004 + (0.0125 / k + 0.0125) / before) & (extra > 6 * noise)
    for _, days in result.groupby(result.index.str[:4]).groups.items():
        if differs[days].sum() <= rare:
            paid = days[differs[days] & (gap[days] <= 0.15) & (a[days] > plain[days])]
            result[paid] = a[paid]
        elif (jump[days].abs() > 0.02).sum() <= rare:
            paid = days[(jump[days] > 0.02) & (jump[days] < 0.15 * before[days])]
            result[paid] = (raw.close[paid] + jump[paid]) / before[paid] - 1
        else:
            result[days] = (plain + extra.where(odd, 0))[days]
    return result


def clean(symbol, calendar):
    if symbol in WRONG_COMPANY:
        return None
    adjusted, raw = load("qfq", symbol), load("hfq", symbol)
    days = adjusted.index.intersection(raw.index).intersection(calendar)
    if len(days) < 60:
        return None
    gaps = np.flatnonzero(np.diff(calendar.get_indexer(days)) > 20)
    if len(gaps):  # 长期停牌或代码换了公司：只用最后一段
        days = days[gaps[-1] + 1:]
    adjusted, raw = adjusted.loc[days], raw.loc[days]
    a = adjusted.close / adjusted.close.shift() - 1
    b = raw.close / raw.close.shift() - 1
    gap = (a - b).abs()
    result = b.copy() if symbol in OTHER_DIVIDENDS else add_dividends(b, a, adjusted, raw)
    for day in result.index[gap > 0.15]:
        result[day] = true_move(b[day], a[day] if adjusted.close[day] > 0 and adjusted.close.shift()[day] > 0 else None)
    for name, day in MISSED_SPLITS:
        if name == symbol and day in result.index:
            result[day] = (1 + b[day]) * 2 - 1
    for name, day in CORPORATE_ACTIONS:
        if name == symbol and day in result.index:
            result[day] = 0.0
    return {"returns": result, "intraday": raw.close / raw.open.where(raw.open > 0) - 1,
            "price": raw.close, "dollars": raw.close * raw.volume}


def main():
    for kind in ("qfq", "hfq"):
        (CACHE / kind).mkdir(parents=True, exist_ok=True)
    jobs = [(k, s, i) for k in ("qfq", "hfq") for s in UNIVERSE["code"] for i in range(len(WINDOWS))]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, jobs))
    calendar = load("qfq", "SPY").index
    parts = {s: p for s in UNIVERSE["code"] if (p := clean(s, calendar)) is not None}
    tables = {k: pd.DataFrame({s: p[k] for s, p in parts.items()}).reindex(calendar)
              for k in ("returns", "intraday", "price", "dollars")}
    # 数据源有两天（2012-06-29、2014-07-16）几乎全部缺失：沿用前一天价格，收益会计入下一天，避免误判为不可交易
    count = tables["price"].notna().sum(axis=1)
    missing = count < count.rolling(20).median() * 0.5
    for k in ("price", "dollars"):
        tables[k] = tables[k].where(~missing, tables[k].ffill(limit=3))
    start = {s: tables["price"][s].first_valid_index() for s in parts}
    pools = {"okx": [s for s in UNIVERSE["okx"] if s in parts],
             "large_2011": [s for s in UNIVERSE["large_2011"] if s in parts and start[s] < "2011-02-01"]}
    pd.to_pickle((tables, pools), CACHE / "clean.pkl")
    print({k: len(v) for k, v in pools.items()})


if __name__ == "__main__":
    main()
