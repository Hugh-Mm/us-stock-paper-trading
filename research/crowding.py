"""限制追强扎堆同一类股票，能不能降低回撤。用法：python research/crowding.py（先运行 borrowed.py）

扎堆用当时已知的数据判断：近 126 个交易日的日收益相关系数。按半年涨幅从高到低选，
如果一只股票和已选中的股票里有 most 只以上相关系数超过 limit，就跳过。
"""
import warnings

import numpy as np

import borrowed as b
import overlap as o

warnings.filterwarnings("ignore")


def spread(limit, most):
    cache = {}

    def pick(t):
        if t in cache:
            return cache[t]
        ranked = o.strong(t, 60)
        r = o.R[t - 125:t + 1][:, ranked]
        c = np.corrcoef(r.T) if len(ranked) > 1 else np.ones((1, 1))
        chosen = []
        for k in range(len(ranked)):
            if len(chosen) < 10 and sum(c[k, j] > limit for j in chosen) < most:
                chosen.append(k)
        cache[t] = [ranked[k] for k in chosen]
        return cache[t]
    return pick


def main():
    ways = {"追强，不限制": o.strong} | {f"相关超过 {limit} 的最多 {most} 只": spread(limit, most) for limit in (0.5, 0.6, 0.7) for most in (1, 2, 3)}
    for name, pick in ways.items():
        x = o.run(pick)
        curve = (1 + x).cumprod()
        recent = curve["2026-06":]
        shifts = [b.stats((1 + o.run(pick, k)).cumprod()) for k in (4, 8, 12, 16)]
        print(f"{name}：{o.text(x)} 2026 年 6 月以来最深 {(recent / recent.cummax() - 1).min():.0%} | 换调仓日夏普平均 {np.mean([s[2] for s in shifts]):.2f} 回撤平均 {np.mean([s[1] for s in shifts]):.0%} | 平均 {np.mean([len(pick(t - 1)) for t in o.STARTS]):.1f} 只")


if __name__ == "__main__":
    main()
