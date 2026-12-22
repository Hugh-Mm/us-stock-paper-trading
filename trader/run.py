"""跑一轮模拟盘：取价 → 扣资金费 → 每月调仓 → 记录权益。由 GitHub Actions 每小时执行。"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import account, market, strategy

ROOT = Path(__file__).resolve().parent.parent


def load(path, default):
    return json.loads(path.read_text("utf-8")) if path.exists() else default


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), "utf-8")
    os.replace(temp, path)


def quote_problem(symbol, quote, limits, now_ms):
    age = (now_ms - quote["ts"]) / 60000
    if age > limits["max_quote_age_minutes"]:
        return f"{symbol} 报价已过时 {age:.0f} 分钟"
    spread = (quote["ask"] - quote["bid"]) / quote["mid"]
    if spread > limits["max_spread"]:
        return f"{symbol} 买卖价差 {spread:.2%} 过大"
    return None


def signals(config, now, source):
    """返回 (各股票动量, 信号日期, 最近收盘价)。各股票必须更新到同一个交易日。"""
    lookback = config["strategy"]["lookback_days"]
    scores, closes, dates = {}, {}, set()
    for symbol in config["symbols"]:
        rows = source.recent_closes(symbol, now)
        score = strategy.momentum([c for _, c in rows], lookback)
        if score is None:
            raise market.MarketError(f"{symbol} 日线数据不足")
        scores[symbol], closes[symbol] = score, rows[-1][1]
        dates.add(rows[-1][0])
    if len(dates) != 1:
        raise market.MarketError(f"各股票日线日期不一致：{sorted(dates)}")
    return scores, dates.pop(), closes


def step(state, config, now, source):
    """推进一轮，直接修改 state，返回 (成交列表, 页面快照)。"""
    now_ms = int(now.timestamp() * 1000)
    notes, trades = [], []
    symbols = sorted(set(config["symbols"]) | set(state["positions"]))
    quotes = {s: source.quote(s) for s in symbols}
    mids = {s: q["mid"] for s, q in quotes.items()}

    if state["benchmark"] is None:
        state["benchmark"] = {s: mids[s] for s in config["symbols"]}

    for symbol, position in state["positions"].items():
        account.apply_funding(state, symbol, source.funding(symbol, position["funded_to"]), mids[symbol])

    scores, signal_date, closes = {}, None, {}
    try:
        scores, signal_date, closes = signals(config, now, source)
    except market.MarketError as exc:
        notes.append(f"选股信号暂不可用，本轮不调仓：{exc}")

    month = now.astimezone(market.NEW_YORK).strftime("%Y-%m")
    if scores and state["last_rebalance_month"] != month:
        weights = strategy.target_weights(scores, config["strategy"]["top_n"])
        touched = sorted(set(weights) | set(state["positions"]))
        problems = [p for s in touched if (p := quote_problem(s, quotes[s], config["limits"], now_ms))]
        if problems:
            notes.append("推迟到下一轮调仓：" + "；".join(problems))
        else:
            lots = {s: source.lot(s) for s in touched}
            trades = account.rebalance(state, weights, quotes, lots, config, now_ms)
            state["last_rebalance_month"] = month

    base = state["benchmark"]
    cash = state["start_cash"]
    total = account.equity(state, mids)
    hold = cash * sum(mids[s] / base[s] for s in base if s in mids) / len(base)
    spy = cash * mids["SPY"] / base["SPY"] if "SPY" in base and "SPY" in mids else None
    snapshot = {
        "ts": now_ms, "equity": round(total, 2), "hold": round(hold, 2), "spy": spy and round(spy, 2),
        "unrealized": round(account.unrealized(state, mids), 2), "signal_date": signal_date, "notes": notes,
        "market": [{"symbol": s, "price": round(mids[s], 2), "close": closes.get(s),
                    "momentum": scores.get(s), "qty": state["positions"].get(s, {}).get("qty", 0),
                    "entry": state["positions"].get(s, {}).get("entry")} for s in symbols],
    }
    return trades, snapshot


def main(data_dir=ROOT / "docs" / "data", now=None, source=market):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "config.json").read_text("utf-8"))
    now = now or datetime.now(timezone.utc)
    state = load(data_dir / "state.json", None) or account.new_state(config["start_cash"], int(now.timestamp() * 1000))
    history = load(data_dir / "equity.json", [])
    log = load(data_dir / "trades.json", [])

    trades, snapshot = step(state, config, now, source)
    history.append([snapshot["ts"], snapshot["equity"], snapshot["hold"], snapshot["spy"]])
    snapshot["config"] = config
    # 全部算完才写文件：中途出错时账户保持上一轮的状态。state 最后写。
    save(data_dir / "trades.json", log + trades)
    save(data_dir / "equity.json", history)
    save(data_dir / "latest.json", snapshot)
    save(data_dir / "state.json", state)

    print(f"权益 {snapshot['equity']:.2f}，等权持有 {snapshot['hold']:.2f}，本轮成交 {len(trades)} 笔")
    for t in trades:
        print(f"  {t['side']} {t['symbol']} {t['qty']} @ {t['price']}")
    for note in snapshot["notes"]:
        print("  提示：" + note)


if __name__ == "__main__":
    try:
        main()
    except market.MarketError as exc:
        sys.exit(f"本轮失败，账户未改动：{exc}")
