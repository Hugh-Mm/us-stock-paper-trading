import copy
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from trader import account, market, run, strategy

CONFIG = {**json.loads((run.ROOT / "config.json").read_text("utf-8")), "leverage": 1}
FIVE = {**CONFIG, "leverage": 5}
NOW = datetime(2026, 12, 22, 15, tzinfo=timezone.utc)


class FakeMarket:
    """价格、资金费率和动量都可控的行情源。"""

    def __init__(self, now=NOW):
        self.now = now
        self.prices = {s: 100.0 for s in CONFIG["symbols"]}
        self.growth = {s: 0.01 * i for i, s in enumerate(CONFIG["symbols"])}
        self.rates = []
        self.half_spread = 0.0
        self.signals_down = False
        self.bars = {}

    def lows(self, symbol, since_ms, now_ms):
        return {t: self.prices[symbol] * k for t, k in self.bars.items() if t >= since_ms}

    def quote(self, symbol):
        p = self.prices[symbol]
        return {"bid": p * (1 - self.half_spread), "ask": p * (1 + self.half_spread), "mid": p,
                "ts": int(self.now.timestamp() * 1000)}

    def lot(self, symbol):
        return 0.01

    def funding(self, symbol, after_ms):
        return [(t, r) for t, r in self.rates if t > after_ms]

    def recent_closes(self, symbol, now):
        if self.signals_down:
            raise market.MarketError("断线")
        return [(f"d{i:03}", 100.0) for i in range(200)] + [("d200", 100 * (1 + self.growth[symbol]))]


def ms(when):
    return int(when.timestamp() * 1000)


class StrategyTest(unittest.TestCase):
    def test_momentum(self):
        self.assertIsNone(strategy.momentum([1, 2, 3], 3))
        self.assertAlmostEqual(strategy.momentum([1, 2, 3, 4], 3), 3)

    def test_only_rising_stocks_and_rest_in_cash(self):
        self.assertEqual(strategy.target_weights({"A": 0.2, "B": -0.1, "C": None}, 3), {"A": 1 / 3})


class AccountTest(unittest.TestCase):
    def setUp(self):
        self.state = account.new_state(10000, 0)
        self.costs = {"taker_fee": 0.001, "slippage": 0.0}

    def quote(self, price):
        return {"bid": price, "ask": price, "mid": price, "ts": 0}

    def test_round_trip(self):
        account.trade(self.state, "X", 10, self.quote(100), self.costs, 0)
        self.assertAlmostEqual(self.state["cash"], 9999)
        self.assertAlmostEqual(account.equity(self.state, {"X": 110}), 10099)
        account.trade(self.state, "X", -10, self.quote(110), self.costs, 1)
        self.assertAlmostEqual(self.state["cash"], 10000 + 100 - 1 - 1.1)
        self.assertEqual(self.state["positions"], {})

    def test_average_entry(self):
        account.trade(self.state, "X", 1, self.quote(100), self.costs, 0)
        account.trade(self.state, "X", 3, self.quote(200), self.costs, 0)
        self.assertAlmostEqual(self.state["positions"]["X"]["entry"], 175)

    def test_cannot_oversell(self):
        with self.assertRaises(ValueError):
            account.trade(self.state, "X", -1, self.quote(100), self.costs, 0)

    def test_slippage_is_always_against_us(self):
        costs = {"taker_fee": 0, "slippage": 0.01}
        self.assertAlmostEqual(account.trade(self.state, "X", 1, self.quote(100), costs, 0)["price"], 101)
        self.assertAlmostEqual(account.trade(self.state, "X", -1, self.quote(100), costs, 0)["price"], 99)

    def test_funding_long_pays_positive_rate(self):
        account.trade(self.state, "X", 10, self.quote(100), {"taker_fee": 0, "slippage": 0}, 5)
        self.assertAlmostEqual(account.apply_funding(self.state, "X", [(6, 0.001), (7, 0.002)], 100), 3)
        self.assertAlmostEqual(self.state["cash"], 9997)
        self.assertEqual(self.state["positions"]["X"]["funded_to"], 7)

    def test_floor_lot(self):
        self.assertEqual(account.floor_lot(9.689, 0.01), 9.68)
        self.assertEqual(account.floor_lot(0.29, 0.01), 0.29)
        self.assertEqual(account.floor_lot(7.9, 1), 7)


class StepTest(unittest.TestCase):
    def setUp(self):
        self.market = FakeMarket()
        self.state = account.new_state(10000, ms(NOW))

    def step(self, now=NOW):
        self.market.now = now
        return run.step(self.state, CONFIG, now, self.market)

    def test_first_run_buys_top_three_without_leverage(self):
        trades, snap = self.step()
        self.assertEqual({t["symbol"] for t in trades}, set(CONFIG["symbols"][-3:]))
        notional = sum(p["qty"] * 100 for p in self.state["positions"].values())
        self.assertLessEqual(notional, snap["equity"])
        self.assertGreater(notional, 9900)
        self.assertEqual(snap["hold"], 10000)

    def test_trades_once_per_month_and_rotates_next_month(self):
        self.step()
        self.assertEqual(self.step(NOW + timedelta(hours=1))[0], [])
        self.market.growth["AAPL"] = 0.5
        trades, _ = self.step(NOW + timedelta(days=15))
        self.assertEqual(trades[0]["side"], "sell")
        self.assertIn("AAPL", self.state["positions"])
        self.assertEqual(len(self.state["positions"]), 3)

    def test_funding_not_charged_twice_or_before_entry(self):
        self.step()
        cash = self.state["cash"]
        self.market.rates = [(ms(NOW) - 1, 0.5), (ms(NOW) + 1000, 0.001)]
        self.step(NOW + timedelta(hours=1))
        self.step(NOW + timedelta(hours=2))
        notional = sum(p["qty"] * 100 for p in self.state["positions"].values())
        self.assertAlmostEqual(cash - self.state["cash"], notional * 0.001, places=6)

    def test_wide_spread_postpones_rebalance(self):
        self.market.half_spread = 0.01
        trades, snap = self.step()
        self.assertEqual(trades, [])
        self.assertTrue(snap["notes"])
        self.market.half_spread = 0.0
        self.assertEqual(len(self.step(NOW + timedelta(hours=1))[0]), 3)

    def test_missing_signal_keeps_positions(self):
        self.step()
        before = copy.deepcopy(self.state["positions"])
        self.market.signals_down = True
        trades, snap = self.step(NOW + timedelta(days=15))
        self.assertEqual((trades, self.state["positions"]), ([], before))
        self.assertTrue(snap["notes"])

    def test_split_is_not_a_crash(self):
        for n in (10, 3, 1 / 5):
            with self.subTest(n=n):
                self.setUp()
                _, before = self.step()
                self.assertIn("QQQ", self.state["positions"])
                self.market.prices["QQQ"] = 100 / n * 1.02  # 拆股后又涨了 2%
                self.market.bars = {ms(NOW + timedelta(minutes=30)): 0.99}
                trades, after = self.step(NOW + timedelta(hours=1))
                self.assertEqual(trades, [])
                self.assertAlmostEqual(after["equity"], before["equity"] * (1 + 0.02 / 3), delta=1)
                self.assertAlmostEqual(after["hold"], before["hold"] * (1 + 0.02 / 7), delta=1)
                _, later = self.step(NOW + timedelta(hours=2))
                self.assertAlmostEqual(later["equity"], after["equity"], places=1)

    def test_equity_reconciles(self):
        self.step()
        self.market.prices.update({s: 100 + 3 * i for i, s in enumerate(CONFIG["symbols"])})
        self.market.growth["AAPL"] = 0.5
        self.market.rates = [(ms(NOW) + 1000, 0.001)]
        _, snap = self.step(NOW + timedelta(days=15))
        s = self.state
        expected = s["start_cash"] + s["realized"] + snap["unrealized"] - s["fees"] - s["funding"]
        self.assertAlmostEqual(snap["equity"], expected, delta=0.011)


class LeverageTest(unittest.TestCase):
    def setUp(self):
        self.market = FakeMarket()
        self.state = account.new_state(10000, ms(NOW))
        run.step(self.state, FIVE, NOW, self.market)

    def step(self, minutes, config=FIVE):
        now = NOW + timedelta(minutes=minutes)
        self.market.now = now
        return run.step(self.state, config, now, self.market)

    def test_exposure_is_five_times_equity_at_most(self):
        _, snap = self.step(1)
        self.assertLessEqual(snap["exposure"], 5 * snap["equity"])
        self.assertGreater(snap["exposure"], 4.9 * snap["equity"])

    def test_loss_is_amplified(self):
        self.market.prices = {s: 90.0 for s in self.market.prices}
        self.assertAlmostEqual(self.step(1)[1]["equity"], 5000, delta=60)

    def test_low_between_runs_liquidates_even_after_recovery(self):
        self.market.bars = {ms(NOW) + 60000: 0.80}
        trades, snap = self.step(15)
        self.assertEqual({t["side"] for t in trades}, {"liquidation"})
        self.assertEqual((snap["equity"], self.state["positions"]), (0, {}))
        s = self.state
        self.assertAlmostEqual(s["start_cash"] + s["realized"] - s["fees"] - s["funding"], 0, places=6)
        self.market.bars = {}
        self.assertEqual(self.step(60 * 24 * 40)[0], [])  # 爆仓后换月也不再交易

    def test_low_above_threshold_or_before_entry_does_not_liquidate(self):
        self.market.bars = {ms(NOW) - 60000: 0.5, ms(NOW) + 60000: 0.83}
        self.assertEqual(self.step(15)[0], [])

    def test_same_low_only_checked_once(self):
        self.step(15)
        self.market.bars = {ms(NOW) + 60000: 0.5}
        self.assertEqual(self.step(30)[0], [])

    def test_changing_leverage_trades_at_once(self):
        trades, snap = self.step(1, CONFIG)
        self.assertEqual({t["side"] for t in trades}, {"sell"})
        self.assertLessEqual(snap["exposure"], snap["equity"])
        self.assertEqual(self.step(2, CONFIG)[0], [])


class MainTest(unittest.TestCase):
    def test_upgrade_from_old_account_keeps_history_and_plain_account(self):
        with tempfile.TemporaryDirectory() as name:
            folder, source = Path(name), FakeMarket()
            run.main(folder, NOW, source, CONFIG)
            old = json.loads((folder / "state.json").read_text())
            for key in ("leverage", "checked", "liquidated"):
                del old[key]
            (folder / "state.json").write_text(json.dumps(old))
            (folder / "state_1x.json").unlink()
            (folder / "equity.json").write_text(json.dumps([[ms(NOW), 9993.0, 10000, 10000]]))
            source.now = NOW + timedelta(hours=1)
            run.main(folder, source.now, source, FIVE)
            source.now += timedelta(minutes=15)
            run.main(folder, source.now, source, FIVE)
            rows = json.loads((folder / "equity.json").read_text())
            self.assertEqual((len(rows), rows[0][4]), (2, 9993.0))
            plain = json.loads((folder / "state_1x.json").read_text())
            self.assertEqual(plain["positions"], {k: {**v} for k, v in old["positions"].items()})
            self.assertEqual(len(json.loads((folder / "trades.json").read_text())), 6)

    def test_failed_quote_leaves_files_untouched(self):
        with tempfile.TemporaryDirectory() as folder:
            source = FakeMarket()
            run.main(folder, NOW, source)
            before = {p.name: p.read_text() for p in Path(folder).iterdir()}

            def broken(symbol):
                raise market.MarketError("断线")
            source.quote = broken
            with self.assertRaises(market.MarketError):
                run.main(folder, NOW + timedelta(hours=1), source)
            self.assertEqual(before, {p.name: p.read_text() for p in Path(folder).iterdir()})


class PriceTest(unittest.TestCase):
    """两套价格互相核对。"""

    def days(self, prices):
        return {f"2026-{i:03}": (p, 1000.0) for i, p in enumerate(prices)}

    def moves(self, adjusted, raw):
        prices = [p for _, p in market.repaired(self.days(adjusted), self.days(raw))]
        self.assertAlmostEqual(prices[-1], raw[-1])  # 最后一天等于原始价
        return [b / a - 1 for a, b in zip(prices, prices[1:])]

    def test_dividend_comes_from_adjusted_price(self):
        raw, adjusted = [100.0] * 60 + [98.0] * 60, [98.0] * 120  # 除息 2 元
        self.assertAlmostEqual(self.moves(adjusted, raw)[59], 0.0)

    def test_split_leaves_no_fake_crash(self):
        raw, adjusted = [100.0] * 60 + [10.1] * 60, [10.0] * 60 + [10.1] * 60  # 1 拆 10，当天涨 1%
        self.assertAlmostEqual(self.moves(adjusted, raw)[59], 0.01)
        late = [10.0] * 61 + [1.01] * 59  # 复权价的拆股日标错一天
        self.assertLess(max(abs(m) for m in self.moves(late, raw)), 0.011)

    def test_split_ratio_comes_from_both_prices(self):
        for plain, full, real in ((-0.9513, -0.0253, -0.026), (-0.958, 0.0502, 0.05), (-0.8909, 0.0906, 0.091),  # 1 拆 20、25、10，当天涨跌都不小
                                  (6.3316, -0.2668, -0.2668),  # 10 合 1
                                  (-0.5107, 0.0226, 0.0226), (-0.487, 0.1301, 0.1301),  # 分拆出一家公司，不是拆股
                                  (0.0114, 1.004, 0.0114), (-0.0111, -0.8592, -0.0111),  # 复权价出错
                                  (-0.505, None, -0.01)):
            self.assertAlmostEqual(market.true_move(plain, full), real, places=3)

    def test_broken_adjusted_prices_are_ignored(self):
        raw = [100.0 + i % 7 for i in range(120)]
        broken = [p - 105 for p in raw]  # 减去固定金额后变成负数，和 2026 年 12 月的 HON 一样
        for move, a, b in zip(self.moves(broken, raw), raw, raw[1:]):
            self.assertAlmostEqual(move, b / a - 1)

    def test_real_crash_is_kept(self):
        raw = [100.0] * 60 + [62.0] * 60
        self.assertAlmostEqual(self.moves(raw, raw)[59], -0.38)


class CalendarTest(unittest.TestCase):
    def test_unfinished_day_is_ignored(self):
        self.assertEqual(market.last_complete_day(datetime(2026, 12, 22, 20, tzinfo=timezone.utc)), "2026-12-21")
        self.assertEqual(market.last_complete_day(datetime(2026, 12, 22, 22, tzinfo=timezone.utc)), "2026-12-22")


if __name__ == "__main__":
    unittest.main()
