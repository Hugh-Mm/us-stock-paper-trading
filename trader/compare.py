"""四条选股规则的对比账户：各 1 万美元、1 倍、按真实美股价格成交，另有追强 5 只、攻守组合和一直持有 QQQ 的对照账户。

每次运行：取成分股报价 → 每天第一次运行时按复权价修正拆股和分红 → 每月（追热为每年）第一个交易日调仓 → 记录权益。
只在美股常规交易时间成交和记录；结果写入 docs/data/compare.json。
"""
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import freeze, market, rules
from .run import ROOT, load, save

START, BENCHMARK, COST = 10000.0, "QQQ", 0.0007  # 单边手续费加滑点
SAFE = {"steady": 0.5, "hot": 0.5}  # 攻守组合：求稳、追热各一半，只用股票和现金
NAMES = {**rules.RULES, **{k: v[2:] for k, v in rules.VARIANTS.items()}, "safe": ("攻守组合", "求稳、追热各一半；QQQ 收盘低于 200 日线、恐慌指数 VIX 又在 20～30 之间时全部换成现金，其余时间满仓；每月第一个交易日恢复比例")}
VIX = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS&cosd="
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
        """{股票: [(日期, 复权收盘价)]}，只含已经收盘的日子。成交额顺便记下来给 dollars 用。"""
        def one(symbol):
            try:
                return symbol, *market.recent_history(symbol, now)
            except market.MarketError:
                return symbol, [], None
        with ThreadPoolExecutor(6) as pool:
            found = list(pool.map(one, sorted(symbols)))
        self.traded = {s: dollars for s, _, dollars in found if dollars}
        return {s: rows for s, rows, _ in found if rows}

    def dollars(self, symbols):
        """{股票: 近 21 个交易日平均成交额}，来自同一轮的 closes。"""
        return {s: self.traded[s] for s in symbols if s in self.traded}

    def fear(self, day):
        """不晚于 day 的最近一次 VIX 收盘：[日期, 数值]。FRED 在下一个交易日开盘后不久更新。"""
        start = (datetime.fromisoformat(day) - timedelta(days=20)).date().isoformat()
        with urllib.request.urlopen(f"{VIX}{start}", timeout=20) as response:
            rows = [line.split(",") for line in response.read().decode().splitlines()[1:]]
        rows = [[r[0], float(r[1])] for r in rows if len(r) == 2 and r[1] not in ("", ".") and r[0] <= day]
        if not rows:
            raise ValueError("FRED 没有返回 VIX")
        return rows[-1]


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


def resize(p, factor):
    """除权：股数乘以 factor，价格除以 factor，市值不变。"""
    p["qty"], p["entry"], p["last"] = p["qty"] * factor, p["entry"] / factor, p["last"] / factor


def adjust(book, closes):
    """按复权价修正股数：拆股和分红都会让同一天的复权收盘价变小，股数按比例增加（分红视为再投资）。

    刚调过仓的股票没有参照价（close 是 None），等调仓当天收盘后再记：当天除权的话，成交价已经是除权后的，不能再修正一次。
    调仓当天的分红和分拆属于调仓前的持股（owed），等复权价出来后折成现金补上。
    """
    for symbol, p in book["positions"].items():
        rows = dict(closes.get(symbol, []))
        last = max(rows, default="")
        if last >= p["day"]:
            if p["close"] and p["day"] in rows:
                resize(p, p["close"] / rows[p["day"]])
            p["day"], p["close"] = last, rows[last]
    for symbol, (qty, day, close) in list(book.get("owed", {}).items()):
        rows = dict(closes.get(symbol, []))
        if day in rows and max(rows) > day:
            book["cash"] += qty * (close / rows[day] - 1) * rows[min(d for d in rows if d > day)]
            del book["owed"][symbol]


def split_today(book, quotes, today):
    """每天第一轮检查今天有没有拆股，不等复权价更新。

    上次记录的价格和行情里的昨收本来只差几个小时的涨跌，差了整数倍就是拆股或合股。分红幅度小，等复权价更新。
    """
    for symbol, p in book["positions"].items():
        if symbol in quotes:
            ratio = p["last"] / quotes[symbol][1]
            n = min((1.5, *market.SPLITS, *(1 / s for s in market.SPLITS)), key=lambda n: abs(ratio / n - 1))
            if abs(ratio / n - 1) < 0.03:
                resize(p, n)
                p["day"], p["close"] = today, None


def rebalance(book, weights, quotes, now_ms):
    """调到 weights 里的比例，剩下的留现金。成本按买卖差额计。被收购或退市后没有报价的，按最后价格换成现金。"""
    held, today = book["positions"], datetime.fromtimestamp(now_ms / 1000, market.NEW_YORK).date().isoformat()
    prices = {**{s: p["last"] for s, p in held.items()}, **{s: q[0] for s, q in quotes.items()}}
    total = value(book, prices)
    turnover = sum(abs(total * weights.get(s, 0) - held.get(s, {"qty": 0})["qty"] * prices[s]) for s in {*held, *weights})
    total, trades, after = total - COST * turnover * 1.01, [], {}
    for symbol in sorted({*held, *weights}):
        old = held.get(symbol, {"qty": 0.0, "entry": 0.0})
        price = prices[symbol]
        want = total * weights.get(symbol, 0) / price
        delta = want - old["qty"]
        book["cash"] -= delta * price + abs(delta) * price * COST
        if want:
            entry = (old["qty"] * old["entry"] + delta * price) / want if delta > 0 else old["entry"]
            after[symbol] = {"qty": want, "entry": entry, "day": today, "close": None, "last": price}
        if abs(delta) * price >= 1:
            trades.append([now_ms, symbol, round(delta, 4), price])
    book["positions"] = after
    book["owed"] = {s: [p["qty"], p["day"], p["close"]] for s, p in held.items() if p["close"]}
    return trades


def pick(key, table, dollars, held):
    """账户这一期该买的股票和每只的比例。"""
    if key == "qqq":
        return [BENCHMARK], 1.0
    if key == "hot":
        return rules.busiest(dollars), 1 / rules.TOP
    rule, size = rules.VARIANTS.get(key, (key, rules.TOP))[:2]
    return rules.choose(rule, table, held, size), 1 / size


def period(key, today):
    """账户当前属于哪一期；和记录的不同就该调仓。QQQ 只买一次。"""
    return "once" if key == "qqq" else today[:4] if key in rules.YEARLY else today[:7]


def trend(rows):
    """QQQ 离 200 日线多远：[日期, 比例]；历史不够返回 None。"""
    closes = [c for _, c in rows][-200:]
    return [rows[-1][0], round(closes[-1] / (sum(closes) / 200) - 1, 4)] if len(closes) == 200 else None


def braking(state):
    """大盘弱、恐慌又在中间档时空仓。恐慌到 VIX 30 以上往往离底部不远，所以不躲。"""
    return state["trend"][1] < 0 and 20 < state["fear"][1] <= 30


def outdated(state, today):
    """200 日线还停在前一个工作日以前：行情源补得慢，或者刚过完假期。再取一次，直到更新。"""
    day = datetime.fromisoformat(today) - timedelta(days=1)
    while day.weekday() > 4:
        day -= timedelta(days=1)
    return not state.get("trend") or state["trend"][0] < day.date().isoformat()


def safe_period(state, today):
    return f"{today[:7]} {'空仓' if braking(state) else '满仓'}" if state.get("trend") and state.get("fear") else None


def safe_weights(books, quotes):
    """求稳、追热两个账户当前的持仓，各按一半缩小。"""
    out, prices = {}, {s: q[0] for s, q in quotes.items()}
    for key, share in SAFE.items():
        total = value(books[key], prices)
        for symbol, p in books[key]["positions"].items():
            out[symbol] = out.get(symbol, 0) + share * p["qty"] * prices.get(symbol, p["last"]) / total
    return out


def read_fear(state, now, source):
    """更新 VIX。返回能不能用来判断：和 QQQ 是同一天收盘的，或者下午 1 点后还没等到，就用 5 天内最近的。"""
    if not state.get("trend"):
        return False
    day = state["trend"][0]
    if not state.get("fear") or state["fear"][0] < day:
        try:
            state["fear"] = source.fear(day)
        except (OSError, ValueError) as exc:
            state["notes"].append(f"恐慌指数没有取到：{exc}")
            if not state.get("fear"):
                return False
    fresh = state["fear"][0] >= day
    late = now.astimezone(market.NEW_YORK).hour >= 13 and state["fear"][0] >= (datetime.fromisoformat(day) - timedelta(days=5)).date().isoformat()
    return fresh or late


def update_safe(state, today, quotes, now_ms):
    """攻守组合：换月，或者满仓和空仓切换时调仓。要等求稳、追热当期都调完。"""
    book, books, now = state["books"]["safe"], state["books"], safe_period(state, today)
    if book["period"] == now or any(books[k]["period"] != period(k, today) for k in SAFE):
        return
    weights = {} if braking(state) else safe_weights(books, quotes)
    ready = {s: w for s, w in weights.items() if s in quotes}  # 没有报价的多半已经退市，它的份额留现金
    if len(ready) < 0.8 * len(weights):
        state["notes"].append(f"攻守组合：只取到 {len(ready)}/{len(weights)} 只的报价，推迟到下一轮调仓")
        return
    book["trades"] = (book["trades"] + rebalance(book, ready, quotes, now_ms))[-400:]
    book["period"], book["signal"] = now, state["trend"][0]


def upgrade(state):
    """旧文件：补上每个账户的期数；新加的规则从现在开始，之前的曲线按起始资金补平。"""
    for key, book in state["books"].items():
        book.setdefault("period", ("once" if key == "qqq" else state["month"]) if book["positions"] else None)
    for key in NAMES:
        if key not in state["books"]:
            state["books"][key] = {"cash": START, "equity": START, "positions": {}, "trades": [], "period": None}
            state["history"] = [[*row, START] for row in state["history"]]


def read_members(state, today, source):
    """当天的成分名单；取不到就沿用上次的，免得名单网站出问题时账户停摆。"""
    try:
        state["universe"] = source.members(today)
    except market.MarketError as exc:
        if not state.get("universe"):
            raise
        state["notes"].append(f"{exc}，沿用上次的名单")
    return state["universe"]


def step(state, now, source):
    """推进一轮，直接修改 state；休市时返回 False。"""
    now_ms, today = int(now.timestamp() * 1000), now.astimezone(market.NEW_YORK).date().isoformat()
    held = {s for b in state["books"].values() for s in {*b["positions"], *b.get("owed", {})}}
    head = source.quotes([BENCHMARK])
    if BENCHMARK not in head or not session_open(head[BENCHMARK], now):
        return False
    state["notes"], state["rules"] = [], {k: list(v) for k, v in NAMES.items()}
    upgrade(state)
    due = [k for k, b in state["books"].items() if k != "safe" and b["period"] != period(k, today)]
    waiting = outdated(state, today) or safe_period(state, today) is None or state["fear"][0] < state["trend"][0] or state["books"]["safe"]["period"] != safe_period(state, today)
    members = read_members(state, today, source) if due else []
    quotes = source.quotes({*held, *members, BENCHMARK})
    closes = source.closes({*held, *members, BENCHMARK}, now) if due or waiting or state["adjusted"] != today else {}
    if closes:
        for book in state["books"].values():
            adjust(book, closes)
        state["adjusted"] = today
        state["trend"] = trend(closes.get(BENCHMARK, [])) or state.get("trend")
    if state["ts"] and datetime.fromtimestamp(state["ts"] / 1000, market.NEW_YORK).date().isoformat() < today:
        for book in state["books"].values():
            split_today(book, quotes, today)
    if due and not closes:
        state["notes"].append("日线没有取到，推迟到下一轮调仓")
    elif due:
        last = max(rows[-1][0] for rows in closes.values())
        ready = [s for s in members if s in closes and s in quotes and closes[s][-1][0] == last]
        table = rules.facts({s: [c for _, c in closes[s]] for s in ready})
        dollars = source.dollars(ready) if "hot" in due else {}
        lacking = [k for k in due if k != "qqq" and (len(dollars) if k == "hot" else len(table)) < 0.9 * len(members)]
        for key in due:
            if state["started"] is None and lacking:
                state["notes"].append("成分股数据不全，全部账户等数据齐了再一起开始")
                break
            book, count = state["books"][key], len(dollars) if key == "hot" else len(table)
            if BENCHMARK not in closes or key != "qqq" and count < 0.9 * len(members):
                state["notes"].append(f"{NAMES.get(key, [key])[0]}：只取到 {count}/{len(members)} 只成分股的数据，推迟到下一轮调仓")
                continue
            chosen, share = pick(key, table, dollars, book["positions"])
            book["trades"] = (book["trades"] + rebalance(book, dict.fromkeys(chosen, share), quotes, now_ms))[-400:]
            book["period"], book["signal"] = period(key, today), last
            if key != "qqq":
                fact = lambda s: [round(table[s]["change"], 4), round(table[s]["volatility"] * 252 ** 0.5, 4), round(table[s]["rsi"], 1)] if s in table else [None] * 3
                state["picks"][key] = [[s, *fact(s)] for s in chosen]
                state["month"], state["signal"], state["members"] = today[:7], last, len(members)
    if closes and read_fear(state, now, source):
        update_safe(state, today, quotes, now_ms)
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
    for book in state["books"].values():  # 起步时 QQQ 账户的权益，后加入的账户只和它起步以后的 QQQ 比
        if book["trades"] and "base" not in book:
            book["base"] = START if state["started"] is None else state["books"][BENCHMARK.lower()]["equity"]
    if state["history"] and state["history"][-1][0] // 3600000 == now_ms // 3600000:
        state["history"].pop()  # 每小时只留最后一条
    state["history"].append(row)
    state["ts"], state["started"] = now_ms, state["started"] or now_ms
    return True


def new_state():
    return {"started": None, "ts": None, "month": None, "adjusted": None, "signal": None, "members": 0, "picks": {}, "notes": [], "history": [],
            "trend": None, "fear": None, "rules": {k: list(v) for k, v in NAMES.items()}, "start_cash": START,
            "books": {k: {"cash": START, "equity": START, "positions": {}, "trades": [], "period": None} for k in [*NAMES, "qqq"]}}


def main(path=ROOT / "docs" / "data" / "compare.json", now=None, source=None):
    path = Path(path)
    state = load(path, None) or new_state()
    if not step(state, now or datetime.now(timezone.utc), source or Source()):
        print("美股休市，本轮不记录")
        return
    state["freeze"] = freeze.status()
    save(path, state)
    print("权益", {k: b["equity"] for k, b in state["books"].items()}, *state["notes"])


if __name__ == "__main__":
    try:
        main()
    except market.MarketError as exc:
        sys.exit(f"本轮失败，账户未改动：{exc}")
