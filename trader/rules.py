"""四条选股规则。回测（research/rules.py）和模拟账户（trader/compare.py）共用。

输入 closes：{股票: 升序收盘价}，只包含当时的纳指 100 成分股；返回按优先顺序排列的股票，默认最多 10 只。
"""

TOP, HALF_YEAR = 10, 126
RULES = {
    "strong": ("追强", "半年涨幅最高的 10 只；半年下跌的不买"),
    "steady": ("求稳", "半年涨幅名次和低波动名次各占一半，综合最好的 10 只；半年下跌的不买"),
    "dip": ("买回调", "半年涨幅前 30% 的强势股里，RSI 最低的 10 只；半年下跌的不买；已持有的跌出前 20 名才卖"),
    "hot": ("追热", "近 21 个交易日平均成交额最大的 10 只；买入后一直拿，每年 1 月换一次"),
}
YEARLY = {"hot"}  # 其余规则每月换一次
# 调参数后留下来对照的版本：{账户: (用哪条规则, 买几只, 名称, 说明)}
VARIANTS = {"strong5": ("strong", 5, "追强 5 只", "选法和追强一样，但只买半年涨幅最高的 5 只，更集中")}
KEEP = {"dip": 20}  # 已持有的股票只要还在这个名次以内就继续拿；没有写的规则按前 10 名


def change(prices):
    return prices[-1] / prices[-1 - HALF_YEAR] - 1


def volatility(prices):
    moves = [b / a - 1 for a, b in zip(prices[-HALF_YEAR - 1:], prices[-HALF_YEAR:])]
    mean = sum(moves) / len(moves)
    return (sum((m - mean) ** 2 for m in moves) / (len(moves) - 1)) ** 0.5


def rsi(prices, n=14):
    """Wilder RSI，用最近约一年的数据平滑。"""
    prices = prices[-250:]
    steps = [b - a for a, b in zip(prices, prices[1:])]
    up = sum(max(s, 0) for s in steps[:n]) / n
    down = sum(max(-s, 0) for s in steps[:n]) / n
    for s in steps[n:]:
        up, down = (up * (n - 1) + max(s, 0)) / n, (down * (n - 1) + max(-s, 0)) / n
    return 100 - 100 / (1 + up / down) if down else 100.0


def percentile(values):
    """名次换算成 0～1，数值越大名次越高。"""
    order = sorted(values, key=lambda s: (values[s], s))
    return {s: (i + 1) / len(order) for i, s in enumerate(order)}


def facts(closes):
    """每只股票的半年涨幅、波动率和 RSI；历史不足半年的跳过。"""
    return {s: {"change": change(p), "volatility": volatility(p), "rsi": rsi(p)} for s, p in closes.items() if len(p) > HALF_YEAR}


def busiest(dollars):
    """追热：成交额从大到小的前 10 只。"""
    return sorted(dollars, key=lambda s: (-dollars[s], s))[:TOP]


def choose(rule, table, held=(), size=TOP):
    momentum = percentile({s: x["change"] for s, x in table.items()})
    rising = [s for s in table if table[s]["change"] > 0]
    if rule == "strong":
        score = {s: table[s]["change"] for s in rising}
    elif rule == "steady":
        calm = percentile({s: -x["volatility"] for s, x in table.items()})
        score = {s: momentum[s] + calm[s] for s in rising}
    elif rule == "dip":
        score = {s: -table[s]["rsi"] for s in rising if momentum[s] > 0.7}
    else:
        raise ValueError(rule)
    ranked = sorted(score, key=lambda s: (-score[s], s))
    stay = [s for s in ranked[:KEEP.get(rule, size)] if s in held][:size]
    return stay + [s for s in ranked if s not in stay][:size - len(stay)]
