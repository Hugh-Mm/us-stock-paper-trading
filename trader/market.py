"""行情来源：OKX 公开接口（成交价、资金费率）和腾讯美股日线（选股信号）。都不需要密钥。"""
import json
import math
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
SPLITS = (2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50)  # 常见的拆股倍数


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


def daily_rows(symbol, start, end, kind):
    """腾讯日线 {日期: (收盘价, 成交量)}。kind：qfq 是前复权价；hfq 实际返回未复权的原始价。单次最多约一年。"""
    code = f"us{symbol}.{EXCHANGE.get(symbol, 'OQ')}"
    data = get_json(f"{TENCENT}?param={code},day,{start},{end},300,{kind}").get("data")
    entry = data.get(code, {}) if isinstance(data, dict) else {}
    rows = entry.get(f"{kind}day") or entry.get("day") or []
    return {r[0]: (float(r[2]), float(r[5])) for r in rows if start <= r[0] <= end}


def without_split(gross):
    """gross（今天 ÷ 昨天）接近常见的 1/n 或 n 时视为拆股或合股，返回去掉拆股后的涨跌，否则返回 None。"""
    n = min((n for s in SPLITS for n in (s, 1 / s)), key=lambda n: abs(math.log(gross * n)))
    return gross * n - 1 if abs(math.log(gross * n)) < (0.03 if n > 1 else 0.06) else None


def true_move(plain, full):
    """原始价的涨跌 plain 和复权价的涨跌 full 相差很大时，判断当天真实的涨跌；复权价无效时 full 为 None。

    原始价大跳而复权价正常，是拆股或分拆：倍数由两者之比确定，接近整数就按整数算，否则用复权价。
    不能只看原始价猜倍数：1 拆 20 当天跌 2.5%，看起来更像 1 拆 21。
    其余情况是其中一套价格出错，取幅度最小的解释。
    """
    if full is not None and abs(full) < 0.5 and not 0.7 < 1 + plain < 1.43:
        ratio = (1 + full) / (1 + plain)
        n = round(ratio) if ratio > 1 else 1 / round(1 / ratio)
        if n != 1 and abs(ratio / n - 1) < 0.01:
            return (1 + plain) * n - 1
        if abs(full) <= 0.15:
            return full
    return min((m for m in (plain, without_split(1 + plain), full) if m is not None), key=abs)


def repaired(adjusted, raw):
    """两套价格互相核对，返回连续的复权收盘价 [(日期, 价格)]，最后一天等于原始收盘价。

    复权价偶尔会整段出错（出现过负数），原始价遇到拆股会假暴跌，所以都不能单独用。
    平时两者当天的涨跌几乎相同，用复权价（含股息）；相差太大时，在几种解释里取幅度最小的。
    """
    days = sorted(d for d in set(adjusted) & set(raw) if raw[d][0] > 0)
    moves, odd = [], 0
    for before, day in zip(days, days[1:]):
        plain = raw[day][0] / raw[before][0] - 1
        full = adjusted[day][0] / adjusted[before][0] - 1 if min(adjusted[day][0], adjusted[before][0]) > 0 else None
        odd += full is None or 0.006 + 0.0125 / adjusted[before][0] < abs(full - plain) <= 0.15
        moves.append((plain, full))
    trusted, price, out = odd <= 0.08 * len(moves), raw[days[-1]][0] if days else 0, []
    for day, (plain, full) in zip(reversed(days[1:]), reversed(moves)):
        out.append((day, price))
        if full is not None and abs(full - plain) <= 0.15:
            move = full if trusted else plain
        else:
            move = true_move(plain, full)
        price /= 1 + move
    return [*([(days[0], price)] if days else []), *reversed(out)]


def daily_closes(symbol, start, end):
    """核对过的复权收盘价，升序。"""
    return repaired(daily_rows(symbol, start, end, "qfq"), daily_rows(symbol, start, end, "hfq"))


def recent_history(symbol, now, days=21):
    """近一年核对过的复权收盘价，和近 days 个交易日的平均成交额（美元，用原始价计算；不足 days 天时为 None）。"""
    end = last_complete_day(now)
    start = (datetime.fromisoformat(end) - timedelta(days=330)).date().isoformat()
    raw = daily_rows(symbol, start, end, "hfq")
    last = [raw[d] for d in sorted(raw)][-days:]
    dollars = sum(price * volume for price, volume in last) / days if len(last) == days else None
    return repaired(daily_rows(symbol, start, end, "qfq"), raw), dollars


def recent_closes(symbol, now):
    return recent_history(symbol, now)[0]
