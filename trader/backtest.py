"""用真实美股日线回测，结果写入 docs/data/backtest.json。用法：python -m trader.backtest"""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from . import market, strategy
from .run import ROOT, save

FUNDING_PER_YEAR = 0.04  # 假设值：7 只标的近 90 天 OKX 实际资金费率年化约 0.6%～7.6%
WARMUP = 253  # 各策略从同一天开始


def download(symbols, first_year):
    jobs = [(s, k, y) for s in symbols for k in ("qfq", "hfq") for y in range(first_year, date.today().year + 1)]
    end = market.last_complete_day(market.datetime.now(market.NEW_YORK))
    with ThreadPoolExecutor(4) as pool:
        parts = pool.map(lambda j: market.daily_rows(j[0], f"{j[2]}-01-01", min(f"{j[2]}-12-31", end), j[1]), jobs)
        rows = {(s, k): {} for s, k, _ in jobs}
        for (symbol, kind, _), part in zip(jobs, parts):
            rows[symbol, kind].update(part)
    closes = {s: dict(market.repaired(rows[s, "qfq"], rows[s, "hfq"])) for s in symbols}  # 整段拼好再核对，年份之间才接得上
    days = sorted(set().union(*closes.values()))
    table = {}
    for symbol in symbols:
        last, row = None, []
        for day in days:
            last = closes[symbol].get(day, last)
            row.append(last)
        table[symbol] = row
    return days, table


def simulate(days, table, rule, start, end, cost):
    """每月第一个交易日收盘调仓，只使用前一交易日的数据。返回 (年化, 最大回撤, 夏普)。"""
    index = [i for i, d in enumerate(days) if start <= d <= end and i >= WARMUP]
    equity = peak = 1.0
    drawdown, returns, weights, month = 0.0, [], {}, None
    for i in index[:-1]:
        if days[i][:7] != month:
            month = days[i][:7]
            target = rule(i - 1)
            equity *= 1 - cost * sum(abs(target.get(s, 0) - weights.get(s, 0)) for s in table)
            weights = target
        moves = {s: table[s][i + 1] / table[s][i] for s in weights}
        held = (date.fromisoformat(days[i + 1]) - date.fromisoformat(days[i])).days
        r = sum(w * (moves[s] - 1) for s, w in weights.items()) - sum(weights.values()) * FUNDING_PER_YEAR * held / 365
        weights = {s: w * moves[s] / (1 + r) for s, w in weights.items()}
        equity *= 1 + r
        returns.append(r)
        peak = max(peak, equity)
        drawdown = min(drawdown, equity / peak - 1)
    mean = sum(returns) / len(returns)
    deviation = (sum((r - mean) ** 2 for r in returns) / len(returns)) ** 0.5
    return {"annual": equity ** (252 / len(returns)) - 1, "drawdown": drawdown,
            "sharpe": mean / deviation * 252 ** 0.5}


def momentum_rule(table, lookback, top_n):
    def rule(i):
        scores = {s: c[i] / c[i - lookback] - 1 if i >= lookback and c[i - lookback] else None for s, c in table.items()}
        return strategy.target_weights(scores, top_n)
    return rule


def hold_rule(table, symbols):
    def rule(i):
        live = [s for s in symbols if table[s][i]]
        return {s: 1 / len(live) for s in live}
    return rule


def main():
    config = json.loads((ROOT / "config.json").read_text("utf-8"))
    symbols, plan = config["symbols"], config["strategy"]
    cost = sum(config["costs"].values())
    days, table = download(symbols, 2010)
    rest = {s: c for s, c in table.items() if s not in ("NVDA", "TSLA")}
    cases = [
        ("动量前三（本策略）", table, momentum_rule(table, plan["lookback_days"], plan["top_n"])),
        ("7 只等权持有", table, hold_rule(table, symbols)),
        ("只持有 SPY", table, hold_rule(table, ["SPY"])),
        ("去掉 NVDA、TSLA：动量前三", rest, momentum_rule(rest, plan["lookback_days"], plan["top_n"])),
        ("去掉 NVDA、TSLA：等权持有", rest, hold_rule(rest, list(rest))),
    ]
    periods = [("2011-01-01", "2018-12-31"), ("2019-01-01", days[-1]), ("2011-01-01", days[-1])]
    rows = []
    for name, data, rule in cases:
        results = [simulate(days, data, rule, a, b, cost) for a, b in periods]
        rows.append({"name": name, "results": results})
        print(name, *(f"{r['annual']:7.1%} {r['drawdown']:7.1%} {r['sharpe']:5.2f}" for r in results), sep=" | ")
    save(ROOT / "docs" / "data" / "backtest.json",
         {"through": days[-1], "funding": FUNDING_PER_YEAR, "periods": ["2011–2018", "2019 至今", "全程"], "rows": rows})


if __name__ == "__main__":
    main()
