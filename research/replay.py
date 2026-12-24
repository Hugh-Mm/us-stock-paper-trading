"""把实盘用的代码（trader/compare.py）原样放回历史，一天一天跑，和回测的结果对照。用法：python research/replay.py（先运行 borrowed.py、rules.py）

每个交易日收盘前跑一轮：只给它看到前一天为止的日线、当天的报价和前一天的 VIX，成分股用当时的名单。
两边用的数据相同、代码不同，结果应该几乎一样；不一样就说明其中一边有错。
从 2012 年 8 月开始比：更早的行情有缺口，实盘代码按规定会等数据齐了再调仓。
"""
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

import borrowed as b
import rules as past
from data import CACHE, HERE
from oil import fred

sys.path.insert(0, str(HERE.parent))
from trader import compare, market  # noqa: E402

warnings.filterwarnings("ignore")
FUND, _ = pd.read_pickle(CACHE / "clean.pkl")
START = "2012-08-01"


class Past:
    """历史行情，接口和实盘的 Source 一样。t 是今天在交易日里的位置。"""

    def __init__(self):
        self.t, self.at = 0, {**b.AT, "QQQ": len(b.NAMES)}
        fund = lambda k: FUND[k].QQQ.reindex(b.DAYS).values[:, None]
        self.price = np.hstack([b.T["price"].astype(float).values, fund("price")])
        self.curve = np.hstack([b.C.values.astype(float), np.cumprod(1 + np.nan_to_num(fund("returns")), axis=0)])
        self.money = b.T["dollars"].astype(float).rolling(21).mean().values
        self.vix = fred("VIXCLS").reindex(b.DAYS).ffill()

    def now(self):
        return datetime.fromisoformat(b.DAYS[self.t] + "T15:45").replace(tzinfo=market.NEW_YORK)

    def members(self, day):
        """当时的成分股里有行情的那些；早年约四分之一没有行情，照原样给的话实盘代码会一直等数据。"""
        ok = lambda i: self.price[self.t - 1, i] > 0 and self.price[self.t, i] > 0
        return sorted(s for s in b.NDX[self.t - 1] if s in self.at and ok(self.at[s]))

    def quotes(self, symbols):
        """现价用当天收盘价；昨收按拆股调整过，和真实报价一样。"""
        out, t = {}, self.t
        for s in symbols:
            i = self.at.get(s)
            if i is not None and self.price[t, i] > 0 and self.curve[t - 1, i] > 0:
                out[s] = (self.price[t, i], self.price[t, i] * self.curve[t - 1, i] / self.curve[t, i], f"{b.DAYS[t]} 15:45:00")
        return out

    def closes(self, symbols, now):
        out, t = {}, self.t
        for s in symbols:
            i = self.at.get(s)
            if i is None or not self.price[t - 1, i] > 0:
                continue
            line = self.curve[max(0, t - 227):t, i]
            ok = np.isfinite(line)
            values = (line[ok] / line[-1] * self.price[t - 1, i]).tolist()
            out[s] = list(zip(b.DAYS[max(0, t - 227):t][ok], values))
        return out

    def dollars(self, symbols):
        return {s: self.money[self.t - 1, self.at[s]] for s in symbols if self.money[self.t - 1, self.at[s]] > 0}

    def fear(self, day):
        return [day, float(self.vix[day])]


def main():
    source, state = Past(), compare.new_state()
    order, rows, short, picks, modes = list(state["books"]), [], set(), {}, {}
    for source.t in range(b.FIRST, len(b.DAYS)):
        if not compare.step(state, source.now(), source):
            continue
        picks[b.DAYS[source.t]] = {k: set(state["books"][k]["positions"]) for k in order}
        modes[b.DAYS[source.t]] = "空仓" in (state["books"]["safe"]["period"] or "")
        rows.append([b.DAYS[source.t], *(state["books"][k]["equity"] for k in order)])
        for k in order:
            if state["books"][k]["cash"] < -0.002 * state["books"][k]["equity"] and k not in short:
                short.add(k)
                print("现金为负", k, b.DAYS[source.t], f"{state['books'][k]['cash'] / state['books'][k]['equity']:.1%}", state["notes"])
        state["history"] = state["history"][-3:]
    live = pd.DataFrame(rows, columns=["day", *order]).set_index("day")[START:]
    r, p = pd.read_pickle(CACHE / "indexes.pkl")
    curves, held = past.run(r, p)
    curves["hot"] = past.hot(r, p)
    curves["safe"] = past.safe(curves, FUND["returns"].QQQ)
    curves["qqq"] = (1 + FUND["returns"].QQQ.reindex(curves["strong"].index).fillna(0)).cumprod()
    print(f"{live.index[0]} 到 {live.index[-1]}。账户：实盘代码 / 回测代码（年化、最大回撤），每日收益相关系数，差超过 0.3% 的天数，最大的三次")
    for k in order:
        a, c = live[k] / live[k].iloc[0], curves[k].reindex(live.index)
        x, y = a.pct_change().dropna(), c.pct_change().dropna()
        gap, m, n = (x - y).abs(), b.stats(a), b.stats(c / c.iloc[0])
        print(f"  {compare.NAMES.get(k, ['持有 QQQ'])[0]}：{m[0]:.2%} / {n[0]:.2%}，{m[1]:.1%} / {n[1]:.1%}，{x.corr(y):.4f}，{(gap > 0.003).sum()}/{len(gap)}",
              {d: f"{v:.1%}" for d, v in (x - y)[gap.nlargest(3).index].items()})
    for k in held:
        days = [d for d in held[k] if d >= START]
        print(f"  {compare.NAMES[k][0]}：{len(days)} 次调仓，选出的股票不同的有 {sum(picks[d][k] != set(held[k][d]) for d in days)} 次")
    line, vix = (1 + FUND["returns"].QQQ.fillna(0)).cumprod(), fred("VIXCLS").reindex(b.DAYS).ffill()
    brake = ((line < line.rolling(200).mean()) & (vix > 20) & (vix <= 30)).shift(1)
    print(f"  攻守组合：{len(live)} 天里，空仓或满仓的判断不同的有 {sum(modes[d] != bool(brake[d]) for d in live.index)} 天")
    return live, curves


if __name__ == "__main__":
    main()
