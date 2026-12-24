"""回测数据清洗的测试。需要 pandas；GitHub 上跑模拟盘的环境没有安装，会自动跳过。"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
    import pandas as pd
except ImportError:
    raise unittest.SkipTest("没有安装 pandas")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import data  # noqa: E402

DAYS = [d.date().isoformat() for d in pd.bdate_range("2015-01-01", periods=250)]


def prices(values):
    return pd.DataFrame({"close": np.round(values, 2)}, DAYS)


class DividendTest(unittest.TestCase):
    """三种复权做法都要能还原出同样的股息。"""

    def setUp(self):
        rng = np.random.default_rng(3)
        moves = rng.normal(0.0005, 0.012, 250)
        self.paid = np.zeros(250)
        self.paid[[60, 125, 190]] = 0.9
        raw = [100.0]
        for i in range(1, 250):
            raw.append(raw[-1] * (1 + moves[i]) - self.paid[i])
        self.raw = prices(raw)
        plain = self.raw.close.pct_change()
        self.truth = plain + self.paid / self.raw.close.shift()

    def check(self, adjusted):
        plain = self.raw.close.pct_change()
        found = data.add_dividends(plain, adjusted.close.pct_change(), adjusted, self.raw)
        total = lambda r: float((1 + r.fillna(0)).prod())
        self.assertAlmostEqual(total(found) / total(self.truth), 1, delta=0.003)
        self.assertEqual(int((found - plain > 0.004).sum()), 3)

    def test_proportional(self):
        factor = np.ones(250)
        for i in range(248, -1, -1):
            factor[i] = factor[i + 1] * (1 - self.paid[i + 1] / self.raw.close.iloc[i])
        self.check(prices(self.raw.close * factor))

    def test_fixed_amount(self):
        later = self.paid[::-1].cumsum()[::-1]
        self.check(prices(self.raw.close - np.r_[later[1:], 0]))

    def test_magnified(self):
        later = self.paid[::-1].cumsum()[::-1]
        self.check(prices((self.raw.close - np.r_[later[1:], 0] - 40) * 0.8))

    def test_nothing_is_invented(self):
        plain = self.raw.close.pct_change()
        same = data.add_dividends(plain, plain, self.raw, self.raw)
        self.assertAlmostEqual(float((same - plain).abs().sum()), 0)


class SplitTest(unittest.TestCase):
    def test_split_is_removed_and_crash_is_kept(self):
        """两套价格一起跌 49%：在核实过的名单里才算拆股，否则是真的暴跌。"""
        days = pd.bdate_range("2023-01-02", periods=120).strftime("%Y-%m-%d")
        close = pd.Series(100 * (1 + np.sin(np.arange(120)) / 100), days)
        close.iloc[80:] *= 0.51
        table = pd.DataFrame({"open": close, "close": close, "volume": 1e6})
        with patch.object(data, "load", lambda kind, symbol: table):
            self.assertAlmostEqual(data.clean("XYZ", close.index)["returns"].iloc[80], close.iloc[80] / close.iloc[79] - 1)
            with patch.object(data, "MISSED_SPLITS", {("XYZ", days[80])}):
                self.assertAlmostEqual(data.clean("XYZ", close.index)["returns"].iloc[80], 2 * close.iloc[80] / close.iloc[79] - 1)


if __name__ == "__main__":
    unittest.main()
