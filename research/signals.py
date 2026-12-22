"""指标定义和板块分类。回测和每日扫描共用，保证口径一致。"""
import numpy as np
import pandas as pd

SECTORS = {
    "半导体": "ADI ALAB AMAT AMD ARM ASML AVGO AXTI CBRS CRDO INTC KLAC LRCX MPWR MRVL MU NVDA ON QCOM SIMO SNDK TER TSEM TSM TXN UMC WDC SMCI VICR PENG AEHR SKHY",
    "光通信与网络": "AAOI CIEN COHR CSCO GLW LITE NOK POET TTMI FLEX",
    "软件与云": "ACN ADBE APP CRM CRWD DDOG GTLB IBM INTU MDB MSFT NET NOW OKTA ORCL PANW PLTR SHOP SNOW SNPS TEAM TWLO ZM BB",
    "互联网与媒体": "AMZN BIDU BILI CMCSA DIS GOOG GOOGL JD MELI META NFLX NWSA PDD RDDT RUM TTWO TWX DJT",
    "加密与算力": "APLD BMNR COIN CRCL CRWV CYPH FWDI HOOD HUT IREN MARA MSTR NBIS PURR RIOT SECZ",
    "金融": "ALL AXP BAC BK BRK.B BX C COF GS IBKR JPM MA MET MS PYPL RF SOFI USB V WFC",
    "医药": "ABBV ABT AMGN BAX BMY CVS GILD HIMS ILMN ISRG JNJ LLY MDT MRK MRNA NVO OSCR PFE TEM TWST UNH WBA",
    "能源": "BKR COP CVX DVN EQT HAL NOV OXY SLB WMB XOM",
    "电力与核能": "AEP BE CEG ETR EXC FLNC GEV OKLO SMR SO VRT VST",
    "航天与量子": "ASTS FLY INFQ IONQ LUNR ONDS OUST QNT RDW RKLB SPCX",
    "工业与国防": "BA CAT CGNX EMC FCX FDX GD GE HON LMT MMM MP NSC ROK RTN RTX UPS USAR CRML WY",
    "消费": "AMC AVP CL COST CPB CVNA DKNG F GME HD KO LI LOW MCD MDLZ MO NIO NKE PEP PG PM RIVN SLE TGT TSLA WEN WMT",
    "硬件与电信": "AAPL DELL GPRO HPE HPQ OURA SONY T VZ XRX",
}
SECTOR_OF = {s: name for name, members in SECTORS.items() for s in members.split()}

# 每组最多选一个，组与组之间排列组合
GROUPS = [
    ("均线", [("gc20", "20/50 日线金叉（5 日内）"), ("gc50", "50/200 日线金叉（20 日内）"), ("macd", "MACD 金叉（3 日内）"),
             ("stack", "均线多头排列"), ("ma200", "站上 200 日线")]),
    ("成交量", [("surge", "放量上涨"), ("dry", "缩量回调")]),
    ("价格强弱", [("high55", "创 55 日新高"), ("rsi30", "RSI 低于 30"), ("rsimid", "RSI 50–70"), ("rsi70", "RSI 高于 70"),
               ("mom", "半年涨幅前 20%")]),
    ("市场情绪", [("fear", "恐慌：VIX ≥ 25"), ("relief", "恐慌消退：VIX 从高点回落两成"), ("calm", "平静：VIX < 15")]),
    ("消息跳空", [("gapup", "利好跳空（3 日内）"), ("gapdown", "利空跳空（3 日内）")]),
    ("板块", [("hot", "热门板块"), ("cold", "冷门板块")]),
]
NAMES = {key: name for _, items in GROUPS for key, name in items}


def rsi(close, n=14):
    change = close.diff()
    smooth = lambda x: x.ewm(alpha=1 / n, adjust=False, min_periods=n * 5).mean()
    return 100 - 100 / (1 + smooth(change.clip(lower=0)) / smooth(-change.clip(upper=0)))


def sector_returns(close, days=21):
    """每只股票所在板块近一个月的平均涨幅（不含它自己），以及板块排名用的整体涨幅。"""
    move = (close / close.shift(days) - 1).clip(-0.9, 3)
    peers, whole = {}, {}
    for name in SECTORS:
        members = [s for s in close if SECTOR_OF.get(s) == name]
        total, count = move[members].sum(axis=1), move[members].notna().sum(axis=1)
        whole[name] = (total / count).where(count >= 4)
        for s in members:
            peers[s] = ((total - move[s].fillna(0)) / (count - move[s].notna())).where(count >= 4)
    return pd.DataFrame(peers), pd.DataFrame(whole)


def compute(close, gap, dollars, vix, eligible):
    """close 为复权指数，gap 为隔夜涨幅。返回 {指标: 布尔表}，全部只用当日收盘及以前的数据。"""
    mean = lambda k: close.rolling(k).mean()
    ma20, ma50, ma200 = mean(20), mean(50), mean(200)
    crossed = lambda a, b, days: ((a > b) & (a.shift() <= b.shift())).rolling(days).max().eq(1) & (a > b)
    fast = close.ewm(span=12, min_periods=60).mean() - close.ewm(span=26, min_periods=60).mean()
    slow = fast.ewm(span=9, min_periods=9).mean()
    usual = dollars.rolling(20, min_periods=15).mean().shift()
    strength = rsi(close)
    recent = lambda x: x.rolling(3, min_periods=1).max().eq(1)
    half_year = (close / close.shift(126) - 1).where(eligible)
    peers, whole = sector_returns(close.where(eligible))
    peers = peers.reindex(columns=close.columns)
    top, bottom = (whole.quantile(q, axis=1) for q in (0.75, 0.25))
    fear = vix.reindex(close.index).ffill()
    peak = fear.rolling(10).max()
    everyone = lambda flag: pd.DataFrame(np.repeat(flag.values[:, None], close.shape[1], axis=1), close.index, close.columns)
    return {
        "gc20": crossed(ma20, ma50, 5), "gc50": crossed(ma50, ma200, 20), "macd": crossed(fast, slow, 3),
        "stack": (close > ma20) & (ma20 > ma50) & (ma50 > ma200), "ma200": close > ma200,
        "surge": (close > close.shift()) & (dollars > 2 * usual),
        "dry": (close < close.shift(5)) & (dollars.rolling(5).mean() < 0.8 * dollars.rolling(60, min_periods=50).mean()),
        "high55": close >= close.rolling(55).max(), "rsi30": strength < 30,
        "rsimid": (strength >= 50) & (strength <= 70), "rsi70": strength > 70,
        "mom": half_year.rank(axis=1, pct=True) > 0.8,
        "fear": everyone(fear >= 25), "relief": everyone((peak >= 25) & (fear <= 0.8 * peak)), "calm": everyone(fear < 15),
        "gapup": recent((gap >= 0.03) & (dollars > 2 * usual)), "gapdown": recent((gap <= -0.03) & (dollars > 2 * usual)),
        "hot": peers.ge(top, axis=0), "cold": peers.le(bottom, axis=0),
    }


# 评分标准：每项 (键, 看多条件, 看空条件, 分值)，看多加分、看空扣同样的分，合计 −100 到 +100
SCORES = [
    ("均线", [("above", "在 200 日线上方", "在 200 日线下方", 10), ("align", "均线多头排列", "均线空头排列", 10),
             ("cross", "20/50 日线金叉（5 日内）", "20/50 日线死叉（5 日内）", 5), ("macd", "MACD 金叉（3 日内）", "MACD 死叉（3 日内）", 5)]),
    ("成交量", [("volume", "放量上涨", "放量下跌", 10), ("quiet", "上升趋势中缩量回调", "下降趋势中缩量反弹", 5)]),
    ("价格强弱", [("momentum", "半年涨幅前 20%", "半年涨幅后 20%", 10), ("break", "创 55 日新高", "创 55 日新低", 10),
               ("rsi", "RSI 50–70", "RSI 30–50", 5)]),
    ("消息跳空", [("gap", "放量跳空上涨 3% 以上（3 日内）", "放量跳空下跌 3% 以上（3 日内）", 15)]),
    ("板块", [("sector", "热门板块", "冷门板块", 15)]),
]
POINTS = {key: points for _, items in SCORES for key, _, _, points in items}


def components(close, gap, dollars, eligible):
    """每个评分项取 +1（看多）、−1（看空）或 0，只用当日收盘及以前的数据。"""
    mean = lambda k: close.rolling(k).mean()
    ma20, ma50, ma200 = mean(20), mean(50), mean(200)
    recent = lambda x, days: x.rolling(days, min_periods=1).max().eq(1)
    up = lambda a, b: (a > b) & (a.shift() <= b.shift())
    side = lambda bull, bear: bull.astype(np.int8) - bear.astype(np.int8)
    fast = close.ewm(span=12, min_periods=60).mean() - close.ewm(span=26, min_periods=60).mean()
    slow = fast.ewm(span=9, min_periods=9).mean()
    heavy = dollars > 2 * dollars.rolling(20, min_periods=15).mean().shift()
    light = dollars.rolling(5).mean() < 0.8 * dollars.rolling(60, min_periods=50).mean()
    strength = rsi(close)
    rank = (close / close.shift(126) - 1).where(eligible).rank(axis=1, pct=True)
    peers, whole = sector_returns(close.where(eligible))
    peers = peers.reindex(columns=close.columns)
    return {
        "above": side(close > ma200, close < ma200),
        "align": side((close > ma20) & (ma20 > ma50) & (ma50 > ma200), (close < ma20) & (ma20 < ma50) & (ma50 < ma200)),
        "cross": side(recent(up(ma20, ma50), 5) & (ma20 > ma50), recent(up(ma50, ma20), 5) & (ma20 < ma50)),
        "macd": side(recent(up(fast, slow), 3) & (fast > slow), recent(up(slow, fast), 3) & (fast < slow)),
        "volume": side(heavy & (close > close.shift()), heavy & (close < close.shift())),
        "quiet": side(light & (close > ma200) & (close < close.shift(5)), light & (close < ma200) & (close > close.shift(5))),
        "momentum": side(rank > 0.8, rank <= 0.2),
        "break": side(close >= close.rolling(55).max(), close <= close.rolling(55).min()),
        "rsi": side((strength >= 50) & (strength <= 70), (strength >= 30) & (strength < 50)),
        "gap": side(recent((gap >= 0.03) & heavy, 3), recent((gap <= -0.03) & heavy, 3)),
        "sector": side(peers.ge(whole.quantile(0.75, axis=1), axis=0), peers.le(whole.quantile(0.25, axis=1), axis=0)),
    }


def total(parts, points=POINTS):
    return sum(parts[k].astype(float) * points[k] for k in points)
