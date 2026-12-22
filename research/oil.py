"""原油价格冲击对美股的影响。用法：python research/oil.py（先运行 borrowed.py 生成行情缓存）

冲击在看结果前定好：WTI 现货 21 个交易日涨或跌 20% 以上，一次冲击后 63 天内不重复计。2020 年 4 月的负油价按 5 美元计。
大盘用纳指 100（1986 年起，不含股息）；板块、个股和四条规则用 2011 年以后。信号晚一天执行，单边成本 0.07%。
"""
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import data
import rules as past
from data import CACHE

warnings.filterwarnings("ignore")
FUNDS = {"能源": "XLE", "科技": "XLK", "金融": "XLF", "工业": "XLI", "医疗": "XLV", "日用消费": "XLP", "可选消费": "XLY", "公用事业": "XLU", "材料": "XLB"}


def fred(series):
    path = CACHE / "fred" / f"{series}.csv"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}", timeout=60).read())
    return pd.read_csv(path, index_col=0, na_values=".").iloc[:, 0].dropna()


def funds():
    names = [*FUNDS.values(), "USO"]
    data.UNIVERSE["code"].update({s: f"us{s}.AM" for s in names})
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(data.fetch, [(k, s, i) for k in ("qfq", "hfq") for s in names for i in range(len(data.WINDOWS))]))
    days = data.load("qfq", "SPY").index
    return pd.DataFrame({s: data.clean(s, days)["returns"] for s in names}).reindex(days)


def shocks(flag, gap=63):
    out = []
    for i in np.flatnonzero(flag.values):
        if not out or i - out[-1] > gap:
            out.append(int(i))
    return out


def sharpe(x):
    return x.mean() / x.std() * 252 ** 0.5


def describe(x):
    c = (1 + x).cumprod()
    return f"年化 {c.iloc[-1] ** (252 / len(x)) - 1:6.1%} 回撤 {(c / c.cummax() - 1).min():6.1%} 夏普 {sharpe(x):.2f}"


def main():
    ndx = fred("NASDAQ100")
    oil = fred("DCOILWTICO").clip(lower=5).reindex(ndx.index).ffill(limit=5)
    move = oil / oil.shift(21) - 1
    before = ndx / ndx.shift(21) - 1
    up, down = shocks(move >= 0.2), shocks(move <= -0.2)
    high = oil > oil.shift(1).rolling(756, min_periods=250).max()
    groups = {"暴涨": up, "  其中股市同时在跌": [i for i in up if before.iloc[i] < 0], "  其中股市同时在涨": [i for i in up if before.iloc[i] >= 0],
              "  其中创三年新高": [i for i in up if high.iloc[max(0, i - 10):i + 1].any()], "暴跌": down}
    rng = np.random.default_rng(1)
    print(f"现在：油价 {oil.dropna().iloc[-1]:.1f}（数据到 {fred('DCOILWTICO').index[-1]}），21 天 {move.iloc[-1]:+.0%}，一年 {oil.iloc[-1] / oil.iloc[-253] - 1:+.0%}")
    print("\n## 冲击之后纳指 100（1986 年以来），括号为随机取同样多日子得到更差结果的概率")
    for name, at in groups.items():
        text = []
        for h in (21, 63, 126, 252):
            f = (ndx.shift(-h) / ndx - 1)
            a = f.iloc[at].dropna()
            pool = f.iloc[260:].dropna().values
            chance = np.mean(rng.choice(pool, (4000, len(a))).mean(1) < a.mean())
            text.append(f"{h}天 {a.mean():+.1%} 中位 {a.median():+.1%} 涨 {np.mean(a > 0):.0%}（{chance:.0%}）")
        print(f"  {name} {len(at)} 次：" + " | ".join(text))
    print("  平时：" + " | ".join(f"{h}天 {(ndx.shift(-h) / ndx - 1).iloc[260:].mean():+.1%} 中位 {(ndx.shift(-h) / ndx - 1).iloc[260:].median():+.1%}" for h in (21, 63, 126, 252)))
    f = ndx.shift(-126) / ndx - 1
    print("  暴涨日期与之后半年：" + " ".join(f"{ndx.index[i][:7]}{f.iloc[i]:+.0%}" for i in up))
    print("  暴跌日期与之后半年：" + " ".join(f"{ndx.index[i][:7]}{f.iloc[i]:+.0%}" for i in down))

    r = ndx.pct_change().fillna(0)
    after = lambda at, n: pd.Series([any(0 <= t - i < n for i in at) for t in range(len(r))], r.index)
    alarms = {"暴涨后空仓 3 个月": after(up, 63), "暴涨后空仓 6 个月": after(up, 126), "股跌油涨后空仓 3 个月": after(groups["  其中股市同时在跌"], 63),
              "3 个月涨 30% 以上时空仓": oil / oil.shift(63) > 1.3, "半年涨 50% 以上时空仓": oil / oil.shift(126) > 1.5, "一年涨 50% 以上时空仓": oil / oil.shift(252) > 1.5,
              "一年翻倍时空仓": oil / oil.shift(252) > 2, "高于三年高点时空仓": high.rolling(21).max() == 1, "暴跌后空仓 3 个月": after(down, 63),
              "3 个月跌 25% 以上时空仓": oil / oil.shift(63) < 0.75, "一年跌 30% 以上时空仓": oil / oil.shift(252) < 0.7}
    print(f"\n## 用油价给大盘择时（{len(alarms)} 种），一直持有：{describe(r[260:])}")
    base = [sharpe(x) for x in (r[260:][lambda x: x.index < "2011"], r[lambda x: x.index >= "2011"])]
    print(f"   一直持有分段夏普 {base[0]:.2f} / {base[1]:.2f}")
    for name, flag in alarms.items():
        hold = 1 - flag.astype(float).shift(1).fillna(0)
        x = (r * hold.shift(1).fillna(1) - hold.diff().abs().fillna(0) * 0.0007)[260:]
        a, b = sharpe(x[x.index < "2011"]), sharpe(x[x.index >= "2011"])
        print(f"  {name}：{describe(x)} 分段 {a:.2f} / {b:.2f} 空仓 {1 - hold[260:].mean():.0%}{'  ★' if a > base[0] and b > base[1] else ''}")

    alert = ((move >= 0.2) & high).rolling(252, min_periods=1).max()
    print("\n## 油价警戒：21 天涨 20% 以上且创三年新高，之后 252 天空仓（看过上面结果后才提出）")
    print(f"  最近触发 {ndx.index[np.flatnonzero(((move >= 0.2) & high).values)[-1]]}，现在{'在' if alert.iloc[-1] else '不在'}警戒期")
    keep = 1 - alert.shift(2).fillna(0)
    x = r * keep - keep.diff().abs().fillna(0) * 0.0007
    split = lambda z: f"{sharpe(z[z.index < '2011']):.2f} / {sharpe(z[z.index >= '2011']):.2f}"
    print(f"  纳指 100：{describe(x[260:])} 分段 {split(x[260:])} 空仓 {1 - keep[260:].mean():.0%}")
    bear = ((r.index >= "2000") & (r.index < "2003")) | ((r.index >= "2007-06") & (r.index < "2009-07"))
    calm = ~bear & (np.arange(len(r)) >= 260)
    print(f"  去掉 2000–2002 和 2007–2009：一直持有 {describe(r[calm])}；警戒 {describe(x[calm])}")

    e = funds()
    stocks, price = pd.read_pickle(CACHE / "indexes.pkl")
    curves, _ = past.run(stocks, price)
    curves["hot"] = past.hot(stocks, price)
    q = pd.read_pickle(CACHE / "clean.pkl")[0]["returns"].QQQ
    lines = {past.rules.RULES[k][0]: pd.Series(curves[k]).pct_change() for k in past.rules.RULES}
    lines["QQQ"] = q
    allr = pd.concat([e.rename(columns={v: k for k, v in FUNDS.items()}), pd.DataFrame(lines)], axis=1)
    allr = allr[allr.index >= "2011-02"]
    week = (1 + allr.fillna(0)).groupby(pd.to_datetime(allr.index).to_period("W").astype(str)).prod() - 1
    print("\n## 油价涨 10%（USO 周收益），扣除大盘影响后的变动；前后两段")
    parts = [week[week.index < "2019"], week[week.index >= "2019"]]
    for name in [*FUNDS, *lines]:
        text = []
        for w in parts:
            x = np.column_stack([np.ones(len(w)), w.USO] + ([] if name == "QQQ" else [w.QQQ]))
            b, *_ = np.linalg.lstsq(x, w[name].values, rcond=None)
            u = w[name].values - x @ b
            se = np.sqrt(np.linalg.inv(x.T @ x)[1, 1] * (u @ u) / (len(w) - x.shape[1]))
            text.append(f"{b[1] * 0.1:+.2%} t {b[1] / se:+.1f}")
        print(f"  {name}：" + " | ".join(text))
    days = allr.index
    safe = keep.reindex(days).ffill()
    print("\n## 四条规则加上油价警戒，2011 年以来")
    for name in lines:
        y = allr[name].fillna(0)
        z = y * safe - safe.diff().abs().fillna(0) * 0.0007
        print(f"  {name}：原来 {describe(y)}；警戒时空仓 {describe(z)}；2022 年以前夏普 {sharpe(y[y.index < '2022']):.2f} → {sharpe(z[z.index < '2022']):.2f}")
    total = (1 + allr.fillna(0)).cumprod()
    level = oil.reindex(days).ffill()
    m = level / level.shift(21) - 1
    print("\n## 2011 年以来：冲击当月和之后 3 个月，各账户减 QQQ")
    for title, at in (("暴涨", shocks(m >= 0.2)), ("暴跌", shocks(m <= -0.2))):
        at = [i for i in at if i >= 21]
        print(f"  {title} {len(at)} 次 {[days[i][:7] for i in at]}")
        for name in ["能源", *lines]:
            now, nxt = [], []
            for i in at:
                now.append(total[name].iloc[i] / total[name].iloc[i - 21] - (0 if name == "QQQ" else total.QQQ.iloc[i] / total.QQQ.iloc[i - 21]) - (1 if name == "QQQ" else 0))
                if i + 63 < len(days):
                    nxt.append(total[name].iloc[i + 63] / total[name].iloc[i] - (0 if name == "QQQ" else total.QQQ.iloc[i + 63] / total.QQQ.iloc[i]) - (1 if name == "QQQ" else 0))
            print(f"    {name}{'（本身）' if name == 'QQQ' else ''}：当月 {np.mean(now):+.1%}（{np.sum(np.array(now) > 0)}/{len(now)}） 之后 {np.mean(nxt):+.1%}（{np.sum(np.array(nxt) > 0)}/{len(nxt)}）")
    print("\n## 油价上涨时换成能源股，否则 QQQ")
    print(f"  一直持有 QQQ：{describe(allr.QQQ)}")
    for n in (21, 63, 126, 252):
        for need in (0, 0.2):
            flag = (level / level.shift(n) - 1 > need).astype(float).shift(2).fillna(0)
            x = allr["能源"].fillna(0) * flag + allr.QQQ * (1 - flag) - flag.diff().abs().fillna(0) * 0.0014
            print(f"  {n} 天涨 {need:.0%} 以上：{describe(x)} 分段 {sharpe(x[x.index < '2019']):.2f} / {sharpe(x[x.index >= '2019']):.2f}")
    for k in (0.1, 0.2):
        x = allr["能源"].fillna(0) * k + allr.QQQ * (1 - k)
        print(f"  固定放 {k:.0%} 能源：{describe(x)}")


if __name__ == "__main__":
    main()
