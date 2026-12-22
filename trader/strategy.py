"""选股规则：过去 N 个交易日涨幅最高、且涨幅为正的前几只，等权持有。回测和模拟盘共用。"""


def momentum(closes, lookback):
    """closes 为升序收盘价；数据不足时返回 None。"""
    if len(closes) <= lookback:
        return None
    return closes[-1] / closes[-1 - lookback] - 1


def target_weights(scores, top_n):
    """每只固定占 1/top_n；上涨的不足 top_n 只时，剩余部分留现金。"""
    ranked = sorted((s for s in scores if scores[s] is not None), key=lambda s: scores[s], reverse=True)
    return {s: 1 / top_n for s in ranked[:top_n] if scores[s] > 0}
