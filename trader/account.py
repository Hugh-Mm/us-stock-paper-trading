"""模拟账户记账：U 本位永续、全仓模式、只做多。

权益 = 现金 + 未实现盈亏。买入不扣现金（合约保证金模式），手续费、资金费和已实现盈亏计入现金。
权益跌到维持保证金以下时全部强平，剩余保证金视为全部损失。
"""
import math

from .market import SPLITS


def new_state(cash, now_ms):
    return {"start_cash": cash, "started": now_ms, "cash": cash, "positions": {}, "fees": 0.0,
            "funding": 0.0, "realized": 0.0, "last_rebalance_month": None, "benchmark": None,
            "leverage": None, "checked": now_ms, "liquidated": None}


def unrealized(state, mids):
    return sum(p["qty"] * (mids[s] - p["entry"]) for s, p in state["positions"].items())


def equity(state, mids):
    return state["cash"] + unrealized(state, mids)


def split(state, mids):
    """价格和上一轮差了整数倍就是拆股或合股，OKX 会按比例调整合约：股数、成本价和对照的起始价一起改，权益不变。

    这几只大公司和指数基金不会在两轮之间真的跌掉四成，所以容许一成左右的涨跌。
    """
    for symbol, before in state.get("prices", {}).items():
        if symbol not in mids:
            continue
        n = min((n for s in SPLITS for n in (s, 1 / s)), key=lambda n: abs(math.log(before / mids[symbol] / n)))
        if abs(math.log(before / mids[symbol] / n)) < 0.12:
            if symbol in state["benchmark"]:
                state["benchmark"][symbol] /= n
            if symbol in state["positions"]:
                position = state["positions"][symbol]
                position["qty"], position["entry"] = round(position["qty"] * n, 8), position["entry"] / n
    state["prices"] = dict(mids)


def apply_funding(state, symbol, events, price):
    """多头在费率为正时付钱。用当前价近似结算时的标记价。"""
    position = state["positions"][symbol]
    paid = sum(rate for _, rate in events) * position["qty"] * price
    state["cash"] -= paid
    state["funding"] += paid
    if events:
        position["funded_to"] = events[-1][0]
    return paid


def floor_lot(qty, lot):
    decimals = max(0, -math.floor(math.log10(lot)))
    return round(math.floor(qty / lot + 1e-9) * lot, decimals)


def trade(state, symbol, delta, quote, costs, now_ms):
    """按对手价加滑点成交，返回成交记录。delta > 0 为买入。"""
    buy = delta > 0
    price = quote["ask"] * (1 + costs["slippage"]) if buy else quote["bid"] * (1 - costs["slippage"])
    qty = abs(delta)
    fee = qty * price * costs["taker_fee"]
    position = state["positions"].get(symbol, {"qty": 0.0, "entry": 0.0, "funded_to": now_ms})
    realized = 0.0
    if buy:
        total = position["qty"] + qty
        position["entry"] = (position["qty"] * position["entry"] + qty * price) / total
        position["qty"] = round(total, 8)
    else:
        if qty > position["qty"] + 1e-9:
            raise ValueError(f"{symbol} 卖出数量超过持仓")
        realized = qty * (price - position["entry"])
        position["qty"] = round(position["qty"] - qty, 8)
    state["cash"] += realized - fee
    state["fees"] += fee
    state["realized"] += realized
    if position["qty"] > 0:
        state["positions"][symbol] = position
    else:
        state["positions"].pop(symbol, None)
    return {"ts": now_ms, "symbol": symbol, "side": "buy" if buy else "sell", "qty": qty,
            "price": round(price, 4), "fee": round(fee, 4), "realized": round(realized, 4)}


def liquidate(state, lows, config):
    """lows 为 {股票: {时间: 最低价}}。按时间逐根检查，触发强平时返回强平记录，否则返回空列表。

    假设同一根 K 线里各股票同时到最低价，结果略偏保守。
    """
    held = state["positions"]
    times = sorted(set.intersection(*(set(lows[s]) for s in held))) if held else []
    for ts in times:
        prices = {s: lows[s][ts] for s in held}
        value = sum(p["qty"] * prices[s] for s, p in held.items())
        if equity(state, prices) > value * (config["maintenance_margin"] + config["costs"]["taker_fee"]):
            continue
        records = []
        for symbol in sorted(held):
            p = held[symbol]
            gain = p["qty"] * (prices[symbol] - p["entry"])
            state["realized"] += gain
            state["cash"] += gain
            records.append({"ts": ts, "symbol": symbol, "side": "liquidation", "qty": p["qty"],
                            "price": prices[symbol], "fee": 0, "realized": round(gain, 4)})
        state["fees"] += state["cash"]  # 剩余保证金归交易所
        state["cash"], state["positions"], state["liquidated"] = 0.0, {}, ts
        return records
    return []


def rebalance(state, weights, quotes, lots, config, now_ms):
    """调到目标权重：先卖后买。weights 合计为杠杆倍数；预留成本，让实际杠杆不超过设定。"""
    costs = config["costs"]
    mids = {s: q["mid"] for s, q in quotes.items()}
    total = max(0.0, equity(state, mids))
    turnover = total * sum(weights.values()) + sum(p["qty"] * mids[s] for s, p in state["positions"].items())
    budget = max(0.0, total - 1.5 * (costs["taker_fee"] + costs["slippage"]) * turnover)  # 按全部换仓的最大成本预留
    orders = []
    for symbol in sorted(set(weights) | set(state["positions"])):
        held = state["positions"].get(symbol, {}).get("qty", 0.0)
        want = floor_lot(budget * weights.get(symbol, 0) / quotes[symbol]["ask"], lots[symbol])
        delta = round(want - held, 8)
        closing = want == 0 and held > 0
        if delta and (closing or abs(delta) * mids[symbol] >= config["limits"]["min_trade_usd"]):
            orders.append((symbol, delta))
    orders.sort(key=lambda o: o[1] > 0)
    return [trade(state, s, d, quotes[s], costs, now_ms) for s, d in orders]
