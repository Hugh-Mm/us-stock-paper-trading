"""美股永续合约本身有没有便宜可占：资金费和周末价格。用法：python research/perps.py

币安公开历史数据（data.binance.vision），2026 年 1–11 月，22 只股票和 ETF。SNDK 中途拆股，已剔除。
"""
import csv
import io
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import data
from data import CACHE

NAMES = "TSLA NVDA AAPL MSFT GOOGL AMZN META MSTR COIN HOOD PLTR INTC CRCL MU AMD AVGO SPY QQQ ORCL TSM NFLX SPCX".split()
EXCHANGE = {"CRCL": "N", "ORCL": "N", "TSM": "N", "SPY": "AM"}
FOLDER, COST = CACHE / "perps", 0.0007


def download(job):
    s, month, kind = job
    path = FOLDER / f"{s}_{month}_{kind}.csv"
    if path.exists():
        return
    part = f"fundingRate/{s}USDT/{s}USDT-fundingRate-{month}.zip" if kind == "f" else f"klines/{s}USDT/1h/{s}USDT-1h-{month}.zip"
    try:
        with urllib.request.urlopen(f"https://data.binance.vision/data/futures/um/monthly/{part}", timeout=40) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        path.write_bytes(z.read(z.namelist()[0]))
    except urllib.error.HTTPError as e:
        if e.code != 404:  # 404 是当月还没上市
            raise


def series(s, kind, time, value, shift=0):
    rows = [r for p in sorted(FOLDER.glob(f"{s}_*_{kind}.csv")) for r in csv.DictReader(p.open())]
    x = pd.Series([float(r[value]) for r in rows], pd.to_datetime([int(r[time]) for r in rows], unit="ms", utc=True).round("h") + pd.Timedelta(hours=shift))
    return x[~x.index.duplicated()]


def stock(s):
    data.UNIVERSE["code"].setdefault(s, f"us{s}.{EXCHANGE.get(s, 'OQ')}")
    for i in range(len(data.WINDOWS)):
        data.fetch(("qfq", s, i))
    return data.load("qfq", s)


def at(day, hour):
    return pd.Timestamp(f"{day} {hour:02d}:00", tz=ZoneInfo("America/New_York")).tz_convert("UTC")


def t(x):
    return x.mean() / x.std() * len(x) ** 0.5


def main():
    FOLDER.mkdir(exist_ok=True)
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(download, [(s, f"2026-{m:02d}", k) for s in NAMES for m in range(1, 12) for k in "fk"]))
        stocks = dict(zip(NAMES, pool.map(stock, NAMES)))
    fee = {s: series(s, "f", "calc_time", "last_funding_rate") for s in NAMES}
    perp = {s: series(s, "k", "open_time", "close", 1) for s in NAMES}
    yearly = {s: f.sum() / (f.index[-1] - f.index[0]).days * 365 for s, f in fee.items()}
    print(f"资金费：做多平均每年付 {np.mean(list(yearly.values())):.1%}；" + " ".join(f"{s} {v:.1%}" for s, v in sorted(yearly.items(), key=lambda x: -x[1])))

    days = [d for d in stocks["SPY"].index if "2026-01-01" <= d < "2026-12-01"]
    weeks = pd.Series(days, pd.to_datetime(days).to_period("W").astype(str)).groupby(level=0).last().tolist()
    held, gains = {}, []
    for a, b in zip(weeks, weeks[1:]):
        t0, t1, score = at(a, 16), at(b, 16), {}
        for s in NAMES:
            c, p, f = stocks[s].close, perp[s], fee[s]
            past = f[(f.index > t0 - pd.Timedelta(days=7)) & (f.index <= t0)]
            if len(past) >= 15 and a in c and b in c and t0 in p and t1 in p:
                score[s] = past.sum(), c[b] / c[a] - p[t1] / p[t0] + f[(f.index > t0) & (f.index <= t1)].sum()
        if len(score) < 8:
            continue
        now = {s: 0.2 for s in sorted(score, key=lambda s: -score[s][0])[:5] if score[s][0] > 0.0015}
        gains.append(sum(w * score[s][1] for s, w in now.items()) - 2 * COST * sum(abs(now.get(s, 0) - held.get(s, 0)) for s in {*now, *held}))
        held = now
    g = pd.Series(gains)
    print(f"买股票、空合约，每周换成资金费最高的 5 只：{len(g)} 周，年化 {g.mean() * 52:+.1%}，t {t(g):.1f}，最大回撤 {(g.cumsum() - g.cumsum().cummax()).min():.1%}")

    rows = []
    for a, b in zip(days, days[1:]):
        if (pd.Timestamp(b) - pd.Timestamp(a)).days < 3:
            continue
        sunday = (pd.Timestamp(b) - pd.Timedelta(days=1)).date()
        for s in NAMES:
            p, k = [perp[s].get(x, np.nan) for x in (at(a, 16), at(sunday, 17), at(b, 11))], stocks[s]
            if a in k.index and b in k.index:
                rows.append((b, p[1] / p[0] - 1, p[2] / p[1] - 1, k.open[b] / k.close[a] - 1))
    e = pd.DataFrame(rows, columns=["day", "weekend", "after", "gap"]).dropna()
    print(f"周末：{e.day.nunique()} 个，合约周末涨跌和周一开盘跳空的相关系数 {e.weekend.corr(e.gap):.2f}，方向一致 {np.mean(np.sign(e.weekend) == np.sign(e.gap)):.0%}")
    side = e.weekend - e.groupby("day").weekend.transform("mean")
    rest = e.after - e.groupby("day").after.transform("mean")
    x = (-np.sign(side) * rest)[side.abs() > 0.01].groupby(e.day).mean()
    print(f"周末涨跌比同类多 1% 以上的反着做，到周一 11 点：每周 {x.mean():+.2%}，t {t(x):.1f}（未扣来回 0.14% 成本）")


if __name__ == "__main__":
    main()
