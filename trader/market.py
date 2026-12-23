"""行情来源：OKX 公开接口（成交价、资金费率）和腾讯美股日线（选股信号）。都不需要密钥。"""
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

OKX = "https://www.okx.com/api/v5"
TENCENT = "https://web.ifzq.gtimg.cn/appstock/app/usfqkline/get"
NEW_YORK = ZoneInfo("America/New_York")
# 腾讯代码后缀：OQ = 纳斯达克，N = 纽交所，AM = NYSE Arca（多数 ETF）
EXCHANGE = {"SPY": "AM", "GLD": "AM"}  # GLD 只在清掉旧持仓时用到


class MarketError(RuntimeError):
    pass


def get_json(url, tries=3):
    error = None
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as exc:
            error = exc
            if attempt < tries - 1:
                time.sleep(2 * (attempt + 1))
    raise MarketError(f"请求失败 {url}: {error}")


def okx(path):
    body = get_json(OKX + path)
    if body.get("code") != "0" or not body.get("data"):
        raise MarketError(f"OKX 返回异常 {path}: {body.get('msg') or body.get('code')}")
    return body["data"]


def inst(symbol):
    return f"{symbol}-USDT-SWAP"


def quote(symbol):
    row = okx(f"/market/ticker?instId={inst(symbol)}")[0]
    bid, ask = float(row["bidPx"] or 0), float(row["askPx"] or 0)
    if bid <= 0 or ask < bid:
        raise MarketError(f"{symbol} 买卖价无效")
    return {"bid": bid, "ask": ask, "mid": (bid + ask) / 2, "ts": int(row["ts"])}


def lot(symbol):
    """最小下单单位，换算成股数。"""
    row = okx(f"/public/instruments?instType=SWAP&instId={inst(symbol)}")[0]
    return float(Decimal(row["lotSz"]) * Decimal(row["ctVal"]) * Decimal(row["ctMult"] or "1"))


def funding(symbol, after_ms):
    """after_ms 之后已结算的资金费率，按时间升序，返回 [(时间, 费率)]。"""
    rows = okx(f"/public/funding-rate-history?instId={inst(symbol)}&limit=400")
    return sorted((int(r["fundingTime"]), float(r["realizedRate"])) for r in rows if int(r["fundingTime"]) > after_ms)


def lows(symbol, since_ms, now_ms):
    """since_ms 之后开始的每根 K 线最低价，返回 {开始时间: 最低价}。间隔越长，K 线越粗，保证不漏时段。"""
    for bar, minutes in (("1m", 1), ("5m", 5), ("1H", 60), ("4H", 240)):
        if now_ms - since_ms < 290 * minutes * 60000:
            break
    rows = okx(f"/market/candles?instId={inst(symbol)}&bar={bar}&limit=300")
    return {int(r[0]): float(r[3]) for r in rows if int(r[0]) >= since_ms}


def last_complete_day(now):
    """最近一个可能已收盘的美东日期；16:30 之前不使用当天的日线。"""
    ny = now.astimezone(NEW_YORK)
    if (ny.hour, ny.minute) < (16, 30):
        ny -= timedelta(days=1)
    return ny.date().isoformat()


def daily_closes(symbol, start, end):
    """前复权收盘价，返回 [(日期, 收盘价)]，升序。单次请求最多约一年。"""
    code = f"us{symbol}.{EXCHANGE.get(symbol, 'OQ')}"
    data = get_json(f"{TENCENT}?param={code},day,{start},{end},300,qfq").get("data")
    entry = data.get(code, {}) if isinstance(data, dict) else {}
    rows = entry.get("qfqday") or entry.get("day") or []
    return [(r[0], float(r[2])) for r in rows if start <= r[0] <= end]


def dollar_volume(symbol, now, days=21):
    """近 days 个交易日的平均成交额（美元）。"""
    end = last_complete_day(now)
    start = (datetime.fromisoformat(end) - timedelta(days=60)).date().isoformat()
    code = f"us{symbol}.{EXCHANGE.get(symbol, 'OQ')}"
    data = get_json(f"{TENCENT}?param={code},day,{start},{end},60,qfq").get("data")
    entry = data.get(code, {}) if isinstance(data, dict) else {}
    rows = [r for r in entry.get("qfqday") or entry.get("day") or [] if r[0] <= end][-days:]
    if len(rows) < days:
        raise MarketError(f"{symbol} 成交额数据不足")
    return sum(float(r[2]) * float(r[5]) for r in rows) / len(rows)


def recent_closes(symbol, now):
    end = last_complete_day(now)
    start = (datetime.fromisoformat(end) - timedelta(days=330)).date().isoformat()
    return daily_closes(symbol, start, end)
