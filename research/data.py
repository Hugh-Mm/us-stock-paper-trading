"""下载并清洗回测用的日线，结果存到 research/cache/clean.pkl。用法：python research/data.py

腾讯的两套价格都不能单独使用：
- qfq（前复权）：部分股票用减法扣分红，早年价格会变成负数，个别拆股日期也标错。
- hfq：实际是未复权的原始价，拆股日会出现假暴跌。
所以平时用原始价算收益，只在除权日用 qfq 修正；两者差距过大时取绝对值最小的合理值。
"""
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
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


def without_split(gross):
    """gross 接近 1/n 或 n 时视为拆股或合股，返回去掉拆股后的收益，否则返回 None。"""
    n = max(1, round(1 / gross)) if gross < 1 else 1 / round(gross)
    if n != 1 and abs(np.log(gross * n)) < (0.03 if gross < 1 else 0.06):
        return gross * n - 1
    return None


def clean(symbol, calendar):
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
    reliable = (adjusted.close > 0).all() and (gap > 0.006).mean() < 0.03
    result = b.copy()
    if reliable:
        dividend = (gap > 0.0015 + 0.011 / adjusted.close) & (gap <= 0.15)
        result[dividend] = a[dividend]
    for day in result.index[gap > 0.15]:
        options = [b[day], without_split(1 + b[day])]
        if adjusted.close[day] > 0 and adjusted.close.shift()[day] > 0:
            options.append(a[day])
        result[day] = min((x for x in options if x is not None), key=abs)
    for day in result.index[(result < -0.3) & (gap <= 0.15)]:
        fixed = without_split(1 + b[day])
        if fixed is not None:
            result[day] = fixed
    if symbol == "NWSA" and "2013-07-01" in result.index:
        result["2013-07-01"] = 0  # 分拆二十一世纪福克斯，不是下跌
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
