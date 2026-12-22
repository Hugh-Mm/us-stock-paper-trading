"""模拟账户记账：U 本位永续、1 倍、只做多。

权益 = 现金 + 未实现盈亏。买入不扣现金（合约保证金模式），手续费、资金费和已实现盈亏计入现金。
"""
import math


def new_state(cash, now_ms):
    return {"start_cash": cash, "started": now_ms, "cash": cash, "positions": {}, "fees": 0.0,
            "funding": 0.0, "realized": 0.0, "last_rebalance_month": None, "benchmark": None}


def unrealized(state, mids):
    return sum(p["qty"] * (mids[s] - p["entry"]) for s, p in state["positions"].items())


def equity(state, mids):
    return state["cash"] + unrealized(state, mids)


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


def rebalance(state, weights, quotes, lots, config, now_ms):
    """调到目标权重：先卖后买。预留成本，保证总持仓不超过权益（不加杠杆）。"""
    costs = config["costs"]
    mids = {s: q["mid"] for s, q in quotes.items()}
    budget = equity(state, mids) * (1 - 2 * (costs["taker_fee"] + costs["slippage"]))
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
