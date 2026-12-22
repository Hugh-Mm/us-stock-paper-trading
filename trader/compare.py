"""三条选股规则的对比账户：各 1 万美元、1 倍、按真实美股价格成交，另有一个一直持有 QQQ 的账户作对照。

每次运行：取成分股报价 → 每天第一次运行时按复权价修正拆股和分红 → 每月第一个交易日调仓 → 记录权益。
只在美股常规交易时间成交和记录；结果写入 docs/data/compare.json。
"""
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from . import market, rules
from .run import ROOT, load, save

START, BENCHMARK, COST = 10000.0, "QQQ", 0.0007  # 单边手续费加滑点
MEMBERS = "https://raw.githubusercontent.com/jmccarrell/n100tickers/main/src/nasdaq_100_ticker_history/n100-ticker-changes-{}.yaml"


class Source:
    """真实行情；测试里换成假的。"""

    def members(self, day):
        """day 当天的纳指 100 成分股。新一年的文件还没发布时沿用上一年的最后名单。"""
        for year in (int(day[:4]), int(day[:4]) - 1):
            try:
                with urllib.request.urlopen(MEMBERS.format(year), timeout=20) as response:
                    return parse_members(response.read().decode(), day)
            except (OSError, ValueError):
                continue
        raise market.MarketError("取不到纳指 100 成分名单")

    def quotes(self, symbols):
        """{股票: (现价, 昨收, 美东时间)}，取不到的不返回。"""
        found, symbols = {}, sorted(symbols)
        for i in range(0, len(symbols), 50):
            url = "https://qt.gtimg.cn/q=" + ",".join("us" + s for s in symbols[i:i + 50])
            try:
                with urllib.request.urlopen(url, timeout=20) as response:
                    text = response.read().decode("gbk", "replace")
            except OSError as exc:
                raise market.MarketError(f"报价请求失败：{exc}") from exc
            for name, body in re.findall(r'v_us([\w.]+)="([^"]*)"', text):
                f = body.split("~")
                if len(f) > 30 and float(f[3] or 0) > 0 and float(f[4] or 0) > 0:
                    found[name] = (float(f[3]), float(f[4]), f[30])
        return found

    def closes(self, symbols, now):
        """{股票: [(日期, 复权收盘价)]}，只含已经收盘的日子。"""
        def one(symbol):
            try:
                return symbol, market.recent_closes(symbol, now)
            except market.MarketError:
                return symbol, []
        with ThreadPoolExecutor(6) as pool:
            return {s: rows for s, rows in pool.map(one, sorted(symbols)) if rows}


def parse_members(text, day):
    """只解析这一种固定格式的 YAML：年初名单，加上按日期排列的调出（difference）和调入（union）。"""
    current, changes, target, date = set(), {}, None, None
    for line in text.splitlines():
        line = line.split("#")[0].rstrip()
        if line.startswith("tickers_on_Jan_1"):
            target = current
        elif m := re.match(r"\s+[\"'](\d{4}-\d\d-\d\d)[\"']:", line):
            date, target = m[1], None
        elif m := re.match(r"\s+(difference|union):", line):
            target = changes.setdefault(date, {}).setdefault(m[1], set())
        elif (m := re.match(r"\s*-\s+[\"']?([A-Z.]+)[\"']?$", line)) and target is not None:
            target.add(m[1])
    for when in sorted(changes):
        if when <= day:
            current = (current - changes[when].get("difference", set())) | changes[when].get("union", set())
    if not 90 <= len(current) <= 110:
        raise ValueError(f"成分股数量异常：{len(current)}")
    return sorted(current)


def session_open(quote, now):
    """用 QQQ 的报价时间判断是否正在常规交易，假日自然会被排除。"""
    ny = now.astimezone(market.NEW_YORK)
    if ny.weekday() > 4 or not (9, 35) <= (ny.hour, ny.minute) < (16, 0):
        return False
    stamp = datetime.strptime(quote[2], "%Y-%m-%d %H:%M:%S").replace(tzinfo=market.NEW_YORK)
    return abs((now - stamp).total_seconds()) < 30 * 60


def value(book, prices):
    return book["cash"] + sum(p["qty"] * prices.get(s, p["last"]) for s, p in book["positions"].items())


def adjust(book, closes, quotes):
    """按复权价修正股数：拆股和分红都会让同一天的复权收盘价变小，股数按比例增加（分红视为再投资）。"""
    for symbol, p in book["positions"].items():
        rows = dict(closes.get(symbol, []))
        if p["day"] in rows and rows[p["day"]] > 0:
            factor = p["close"] / rows[p["day"]]
            p["qty"], p["entry"] = p["qty"] * factor, p["entry"] / factor
            p["day"], p["close"] = max(rows), rows[max(rows)]
        # 除权当天复权价可能还没更新：用报价里的昨收识别拆股，分红幅度小，等复权价更新
        if symbol in quotes and not 0.7 < quotes[symbol][1] / p["close"] < 1.4:
            factor = p["close"] / quotes[symbol][1]
            p["qty"], p["entry"], p["close"] = p["qty"] * factor, p["entry"] / factor, quotes[symbol][1]


def rebalance(book, chosen, slots, quotes, closes, now_ms):
    """调到每只 1/slots；不足名额的留现金。成本按买卖差额计。"""
    prices = {s: q[0] for s, q in quotes.items()}
    total, held = value(book, prices), book["positions"]
    turnover = sum(abs(total / slots * (s in chosen) - held.get(s, {"qty": 0})["qty"] * prices.get(s, 0)) for s in {*held, *chosen})
    each, trades, after = (total - COST * turnover * 1.01) / slots, [], {}
    for symbol in sorted({*held, *chosen}):
        if symbol not in prices:  # 停牌或退市：没有报价就先不动
            after[symbol] = held[symbol]
            continue
        old = held.get(symbol, {"qty": 0.0, "entry": 0.0})
        price = prices[symbol]
        want = each / price if symbol in chosen else 0.0
        delta = want - old["qty"]
        book["cash"] -= delta * price + abs(delta) * price * COST
        if want:
            entry = (old["qty"] * old["entry"] + delta * price) / want if delta > 0 else old["entry"]
            day, close = closes[symbol][-1]
            after[symbol] = {"qty": want, "entry": entry, "day": day, "close": close, "last": price}
        if abs(delta) * price >= 1:
            trades.append([now_ms, symbol, round(delta, 4), price])
    book["positions"] = after
    return trades


def step(state, now, source):
    """推进一轮，直接修改 state；休市时返回 False。"""
    now_ms, today = int(now.timestamp() * 1000), now.astimezone(market.NEW_YORK).date().isoformat()
    held = {s for b in state["books"].values() for s in b["positions"]}
    head = source.quotes([BENCHMARK])
    if BENCHMARK not in head or not session_open(head[BENCHMARK], now):
        return False
    state["notes"], state["rules"] = [], {k: list(v) for k, v in rules.RULES.items()}
    due = state["month"] != today[:7]
    members = source.members(today) if due else []
    quotes = source.quotes({*held, *members, BENCHMARK})
    closes = source.closes({*held, *members, BENCHMARK}, now) if due or state["adjusted"] != today else {}
    if closes:
        for book in state["books"].values():
            adjust(book, closes, quotes)
        state["adjusted"] = today
    if due:
        last = max(rows[-1][0] for rows in closes.values())
        table = rules.facts({s: [c for _, c in closes[s]] for s in members if s in closes and s in quotes and closes[s][-1][0] == last})
        if BENCHMARK not in closes or len(table) < 0.9 * len(members):
            state["notes"].append(f"只取到 {len(table)}/{len(members)} 只成分股的数据，推迟到下一轮调仓")
        else:
            state["picks"] = {}
            for key, book in state["books"].items():
                chosen = [BENCHMARK] if key == "qqq" else rules.choose(key, table, book["positions"])
                if key == "qqq" and book["positions"]:
                    continue
                book["trades"] = (book["trades"] + rebalance(book, chosen, 1 if key == "qqq" else rules.TOP, quotes, closes, now_ms))[-400:]
                if key != "qqq":
                    state["picks"][key] = [[s, round(table[s]["change"], 4), round(table[s]["volatility"] * 252 ** 0.5, 4), round(table[s]["rsi"], 1)] for s in chosen]
            state["month"], state["signal"], state["members"] = today[:7], last, len(members)
    if not any(b["positions"] for b in state["books"].values()):
        return False
    row = [now_ms]
    for book in state["books"].values():
        for symbol, p in book["positions"].items():
            if symbol in quotes:
                p["last"] = quotes[symbol][0]
            else:
                state["notes"].append(f"{symbol} 没有报价，暂按上次价格计算")
        book["equity"] = round(value(book, {}), 2)
        row.append(book["equity"])
    if state["history"] and state["history"][-1][0] // 3600000 == now_ms // 3600000:
        state["history"].pop()  # 每小时只留最后一条
    state["history"].append(row)
    state["ts"], state["started"] = now_ms, state["started"] or now_ms
    return True


def new_state():
    return {"started": None, "ts": None, "month": None, "adjusted": None, "signal": None, "members": 0, "picks": {}, "notes": [], "history": [],
            "rules": {k: list(v) for k, v in rules.RULES.items()}, "start_cash": START,
            "books": {k: {"cash": START, "equity": START, "positions": {}, "trades": []} for k in [*rules.RULES, "qqq"]}}


def main(path=ROOT / "docs" / "data" / "compare.json", now=None, source=None):
    path = Path(path)
    state = load(path, None) or new_state()
    if not step(state, now or datetime.now(timezone.utc), source or Source()):
        print("美股休市，本轮不记录")
        return
    save(path, state)
    print("权益", {k: b["equity"] for k, b in state["books"].items()}, *state["notes"])


if __name__ == "__main__":
    try:
        main()
    except market.MarketError as exc:
        sys.exit(f"本轮失败，账户未改动：{exc}")
