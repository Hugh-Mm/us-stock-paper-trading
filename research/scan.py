"""找出 OKX 美股里每只股票今天满足哪些指标、得多少分，写入 docs/data/signals.json。用法：python research/scan.py"""
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

import data
from signals import POINTS, SECTOR_OF, components, compute, sector_returns, total
from vix import read_vix


def last_close():
    now = datetime.now(ZoneInfo("America/New_York"))
    return (now if (now.hour, now.minute) >= (16, 45) else now - timedelta(days=1)).date()


def load(symbols, end):
    data.WINDOWS = [((end - timedelta(days=760)).isoformat(), end.isoformat())]
    with tempfile.TemporaryDirectory() as folder:
        data.CACHE = Path(folder)
        for kind in ("qfq", "hfq"):
            (data.CACHE / kind).mkdir()
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(data.fetch, [(k, s, 0) for k in ("qfq", "hfq") for s in symbols]))
        calendar = data.load("qfq", "SPY").index
        parts = {s: p for s in symbols if (p := data.clean(s, calendar)) is not None}
    return calendar, {k: pd.DataFrame({s: p[k] for s, p in parts.items()}).reindex(calendar)
                      for k in ("returns", "intraday", "price", "dollars")}


def main(end=None):
    end = end or last_close()
    symbols = data.UNIVERSE["okx"]
    # 板块强弱要和回测一样用全部股票计算，但只列出 OKX 能交易的
    calendar, tables = load(sorted(set(symbols) | set(data.UNIVERSE["large_2011"]) | {"SPY"}), end)
    names = [s for s in tables["returns"] if s != "SPY"]
    r, price, dollars = (tables[k][names] for k in ("returns", "price", "dollars"))
    close = (1 + r.fillna(0)).cumprod().where(price.notna())
    eligible = (price.notna().rolling(253).sum() >= 250) & (price >= 5) & (dollars.rolling(60).median() >= 2e7)
    gap = (1 + r) / (1 + tables["intraday"][names]) - 1
    vix = read_vix((end - timedelta(days=760)).isoformat())
    signals = compute(close, gap, dollars, vix, eligible)
    parts = components(close, gap, dollars, eligible)
    score = total(parts).iloc[-1]
    side = {k: v.iloc[-1] for k, v in parts.items()}
    _, sectors = sector_returns(close.where(eligible))
    today = {k: v.iloc[-1] for k, v in signals.items()}
    stocks = [{"s": s, "sector": SECTOR_OF.get(s, "其他"), "price": round(float(price[s].iloc[-1]), 2),
               "day": round(float(r[s].iloc[-1]), 4), "on": [k for k in today if bool(today[k][s])],
               "score": int(score[s]), "parts": {k: int(side[k][s]) for k in POINTS if side[k][s]}}
              for s in names if s in symbols and bool(eligible[s].iloc[-1])]
    board = sectors.iloc[-1].dropna().sort_values(ascending=False)
    result = {"date": calendar[-1], "vix": float(vix.iloc[-1]), "vix_date": vix.index[-1],
              "sectors": [[k, round(float(v), 4)] for k, v in board.items()], "stocks": stocks}
    path = data.HERE.parent / "docs" / "data" / "signals.json"
    path.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), "utf-8")
    print(calendar[-1], len(stocks), "只股票；板块", result["sectors"][:3], "VIX", result["vix_date"], result["vix"])


if __name__ == "__main__":
    main()
