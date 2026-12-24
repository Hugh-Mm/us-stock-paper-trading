import json
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

from trader import compare, market, rules

NOW = datetime(2026, 12, 22, 11, tzinfo=market.NEW_YORK)
NAMES = [chr(65 + i // 26) + chr(65 + i % 26) for i in range(100)]


WEEK = {d: i for i, d in enumerate(d.isoformat() for d in (date(2026, 1, 1) + timedelta(i) for i in range(500)) if d.weekday() < 5)}
LAST = WEEK["2026-12-21"]


class Fake:
    """100 只股票，编号越大涨得越多，12 月 21 日以后停在 100；QQQ 默认不动。"""

    def __init__(self):
        self.now, self.price, self.last_close, self.missing, self.market = NOW, {}, {}, set(), 0.0
        self.actions, self.late = {}, set()  # 除权：{股票: (除权日, 价格乘以多少)}；late 里的股票复权价没有更新
        self.vix, self.vix_late, self.offline = 15.0, False, set()

    def members(self, day):
        if "members" in self.offline:
            raise market.MarketError("取不到纳指 100 成分名单")
        return NAMES

    def quotes(self, symbols):
        today, stamp, out = self.now.date().isoformat(), self.now.strftime("%Y-%m-%d %H:%M:%S"), {}
        for s in set(symbols) - self.missing:
            day, factor = self.actions.get(s, ("9999", 1))
            price = self.price.get(s, 100.0 * (factor if today >= day else 1))
            out[s] = (price, self.last_close.get(s, price), stamp)
        return out

    def closes(self, symbols, now):
        out, days = {}, [d for d in WEEK if d < now.date().isoformat()][-200:]
        for s in set() if "closes" in self.offline else symbols:
            rise = self.market if s == "QQQ" else (NAMES.index(s) - 30) / 200 if s in NAMES else 0
            day, factor = self.actions.get(s, ("9999", 1))
            known = days[-1] >= day and s not in self.late
            out[s] = []
            for d in days:
                i = min(WEEK[d] - LAST + 199, 199)
                close = 100 / (1 + rise * (1 - i / 199)) * (1.01 if i % 2 and i < 199 else 1)
                out[s].append((d, close * (factor if d >= day or known else 1)))
        return out

    def fear(self, day):
        if "vix" in self.offline:
            raise OSError("断线")
        return [max(d for d in WEEK if d < day) if self.vix_late else day, self.vix]

    def dollars(self, symbols):
        return {s: 1000 - NAMES.index(s) for s in symbols}


class RulesTest(unittest.TestCase):
    def table(self):
        return rules.facts({s: [c for _, c in rows] for s, rows in Fake().closes(NAMES, NOW).items()})

    def test_strong_takes_biggest_gainers(self):
        self.assertEqual(rules.choose("strong", self.table()), NAMES[:-11:-1])

    def test_no_rule_buys_falling_stocks(self):
        table = self.table()
        for key in ("strong", "steady", "dip"):
            chosen = rules.choose(key, table)
            self.assertEqual(len(chosen), 10)
            self.assertTrue(all(table[s]["change"] > 0 for s in chosen))
        falling = {s: {**x, "change": -0.1} for s, x in table.items()}
        self.assertEqual([rules.choose(k, falling) for k in ("strong", "steady", "dip")], [[], [], []])

    def test_dip_takes_lowest_rsi_among_top_thirty_percent(self):
        table = {s: {"change": i / 100 + 0.01, "volatility": 0.02, "rsi": 100 - i} for i, s in enumerate(NAMES)}
        self.assertEqual(rules.choose("dip", table), NAMES[:-11:-1])
        table[NAMES[0]]["rsi"] = 1  # RSI 最低但不够强势
        self.assertNotIn(NAMES[0], rules.choose("dip", table))

    def test_dip_keeps_held_stock_until_rank_twenty(self):
        table = {s: {"change": i / 100 + 0.01, "volatility": 0.02, "rsi": 100 - i} for i, s in enumerate(NAMES)}
        ranked = NAMES[::-1]
        self.assertIn(ranked[19], rules.choose("dip", table, {ranked[19]}))
        self.assertNotIn(ranked[20], rules.choose("dip", table, {ranked[20]}))
        self.assertEqual(len(rules.choose("dip", table, set(ranked[5:18]))), 10)
        self.assertNotIn(ranked[12], rules.choose("strong", table, {ranked[12]}))

    def test_five_stock_variant_takes_the_front_of_strong(self):
        table = self.table()
        chosen, share = compare.pick("strong5", table, {}, set(NAMES[60:70]))
        self.assertEqual(chosen, rules.choose("strong", table)[:5])
        self.assertEqual(share, 0.2)

    def test_rsi(self):
        self.assertEqual(rules.rsi([float(i) for i in range(1, 60)]), 100)
        self.assertAlmostEqual(rules.rsi([10.0, 11.0] * 100), 50, delta=4)


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.source, self.state = Fake(), compare.new_state()

    def step(self, **later):
        self.source.now = NOW + timedelta(**later)
        return compare.step(self.state, self.source.now, self.source)

    def test_first_run_opens_all_accounts(self):
        self.assertTrue(self.step())
        for key, book in self.state["books"].items():
            self.assertEqual(len(book["positions"]), {"qqq": 1, "safe": 20, "strong5": 5}.get(key, 10))
            self.assertAlmostEqual(book["equity"], 9993, delta=0.2)
            self.assertGreaterEqual(book["cash"], 0)

    def test_closed_market_changes_nothing(self):
        before = json.dumps(self.state)
        self.assertFalse(self.step(hours=8))
        self.assertFalse(self.step(days=4))  # 周六
        self.source.now = NOW - timedelta(days=1)  # 报价停在昨天，等于今天休市
        self.assertFalse(compare.step(self.state, NOW, self.source))
        self.assertEqual(before, json.dumps(self.state))

    def test_no_trades_until_next_month(self):
        self.step()
        count = len(self.state["books"]["strong"]["trades"])
        self.step(hours=1)
        self.step(days=1)
        self.assertEqual(len(self.state["books"]["strong"]["trades"]), count)
        self.step(days=13)
        self.assertEqual(self.state["month"], "2027-01")

    def test_hot_buys_most_traded_and_changes_once_a_year(self):
        self.step()
        self.assertEqual(sorted(self.state["books"]["hot"]["positions"]), sorted(NAMES[:10]))
        self.step(days=13)  # 2027 年 1 月 4 日
        self.assertEqual(self.state["books"]["hot"]["period"], "2027")
        count = len(self.state["books"]["hot"]["trades"])
        self.source.price[NAMES[0]] = 200.0
        self.step(days=43)
        self.assertEqual(len(self.state["books"]["hot"]["trades"]), count)

    def share(self, *symbols):
        book = self.state["books"]["safe"]
        return sum(book["positions"].get(s, {"qty": 0})["qty"] * 100 for s in symbols) / 10000

    def test_safe_goes_to_cash_only_in_weak_nervous_market(self):
        book = lambda: self.state["books"]["safe"]
        self.source.market, self.source.vix = -0.5, 17.0  # 大盘弱，但不恐慌：满仓
        self.step()
        self.assertAlmostEqual(self.share(*NAMES), 1.0, places=2)
        count = len(book()["trades"])
        self.step(hours=1)
        self.assertEqual(len(book()["trades"]), count)
        self.source.vix = 25.0  # 大盘弱，恐慌中等：空仓
        self.step(days=1)
        self.assertEqual(book()["positions"], {})
        self.assertAlmostEqual(book()["cash"] / 10000, 1.0, places=2)
        self.source.vix = 35.0  # 极度恐慌：买回
        self.step(days=2)
        self.assertAlmostEqual(self.share(*NAMES), 1.0, places=2)
        self.assertGreaterEqual(book()["cash"], 0)
        self.source.market, self.source.vix = 0.5, 25.0  # 大盘强：满仓
        self.step(days=6)
        self.assertAlmostEqual(self.share(*NAMES), 1.0, places=2)

    def test_safe_waits_for_vix(self):
        self.source.vix_late = True  # VIX 还没更新到 QQQ 的同一天
        self.step()
        self.assertEqual(self.state["books"]["safe"]["positions"], {})
        self.assertEqual(len(self.state["books"]["strong"]["positions"]), 10)
        self.step(hours=2)  # 下午 1 点还没等到，用最近的
        self.assertGreater(self.share(*NAMES), 0.99)
        self.source.offline = {"vix"}  # 完全连不上时，5 天内的旧值也能用
        self.state["books"]["safe"]["period"] = None
        self.step(days=1)
        self.assertIsNone(self.state["books"]["safe"]["period"])
        self.step(days=1, hours=2)
        self.assertEqual(self.state["books"]["safe"]["period"], "2026-12 满仓")

    def test_safe_sells_old_gold_and_bonds(self):
        self.step()
        old = {"qty": 20.0, "entry": 100.0, "day": "2026-12-21", "close": 100.0, "last": 100.0}
        self.state["books"]["safe"].update(cash=6000.0, period="2026-12 下", positions={"GLD": dict(old), "IEF": dict(old)})
        self.step(hours=1)
        self.assertEqual(self.share("GLD", "IEF"), 0)
        self.assertGreater(self.share(*NAMES), 0.99)

    def test_new_rule_joins_running_comparison(self):
        self.step()
        before = json.dumps(self.state["books"]["strong"]["positions"])
        del self.state["books"]["safe"], self.state["trend"]
        self.state["history"] = [row[:-2] + row[-1:] for row in self.state["history"]]
        self.step(hours=1)
        self.assertEqual(json.dumps(self.state["books"]["strong"]["positions"]), before)
        self.assertGreater(self.share(*NAMES), 0.99)
        self.assertEqual({len(row) for row in self.state["history"]}, {8})
        self.assertEqual(self.state["history"][0][-1], 10000)
        self.assertEqual(self.state["books"]["strong"]["base"], 10000)
        self.assertAlmostEqual(self.state["books"]["safe"]["base"], 9993, delta=0.2)  # 加入时 QQQ 账户的权益

    def equity(self):
        return self.state["books"]["strong"]["equity"]

    def test_split_does_not_change_equity(self):
        for ex, feed_is_late in (("2026-12-22", False), ("2026-12-22", True), ("2026-12-23", False), ("2026-12-23", True)):
            with self.subTest(ex=ex, feed_is_late=feed_is_late):  # 12 月 22 日是买入当天
                self.setUp()
                self.source.actions[NAMES[-1]] = (ex, 0.1)  # 1 拆 10
                self.source.late = {NAMES[-1]} if feed_is_late else set()  # 复权价有时一直不修正
                self.step()
                before = self.equity()
                for days in (1, 2, 3):
                    self.step(days=days)
                    self.step(days=days, hours=3)
                    self.assertAlmostEqual(self.equity(), before, places=1)

    def test_split_is_caught_after_a_missed_day(self):
        self.source.actions[NAMES[-1]] = ("2026-12-23", 0.05)
        self.step()
        before = self.equity()
        self.step(days=2)  # 拆股当天没有运行
        self.assertAlmostEqual(self.equity(), before, places=1)

    def test_spin_off_on_the_day_of_purchase(self):
        self.source.actions[NAMES[-1]] = ("2026-12-22", 0.46)  # 买入价已经是分拆后的，第二天不能再修正
        self.step()
        before = self.equity()
        self.step(days=1)
        self.step(days=2)
        self.assertAlmostEqual(self.equity(), before, places=1)

    def test_spin_off_on_rebalance_day_belongs_to_old_shares(self):
        self.step()
        before, strong = self.equity(), self.state["books"]["strong"]
        for factor, kept in ((0.46, True), (0.46, False), (0.98, True)):  # 分拆或分红；调仓后继续持有或卖掉
            with self.subTest(factor=factor, kept=kept):
                state = json.dumps(self.state)
                self.source.actions[NAMES[-1]] = ("2027-01-04", factor)
                if not kept:
                    strong["positions"]["ZZ"] = strong["positions"].pop(NAMES[-1])
                    self.source.actions["ZZ"] = self.source.actions.pop(NAMES[-1])
                self.step(days=13)
                self.step(days=14)
                self.assertAlmostEqual(self.equity(), before, delta=2)
                self.assertEqual(self.state["books"]["strong"]["owed"], {})
                self.state, self.source.actions = json.loads(state), {}
                strong = self.state["books"]["strong"]

    def test_real_crash_is_not_a_split(self):
        self.step()
        book, name = self.state["books"]["strong"], NAMES[-1]
        before = book["positions"][name]["qty"]
        for day, price, previous in ((1, 62.0, 62.0), (1, 30.0, 62.0), (2, 45.0, 45.0)):  # 昨天收盘前真跌了 38%，今天又跌一半，明天再涨五成
            self.source.price[name], self.source.last_close[name] = price, previous
            self.step(days=day)
            self.step(days=day, hours=1)
            self.assertEqual(book["positions"][name]["qty"], before)

    def test_delisted_stock_becomes_cash_at_next_rebalance(self):
        self.step()
        self.source.missing = {NAMES[-1], NAMES[0]}  # 一只在追强里，一只在追热里
        self.step(days=1)
        self.assertAlmostEqual(self.equity(), 9993, delta=0.2)
        self.assertIn(NAMES[-1], self.state["books"]["strong"]["positions"])
        self.step(days=13)
        for key, book in self.state["books"].items():
            self.assertFalse(self.source.missing & set(book["positions"]))
            self.assertTrue(0 <= book["cash"] < 0.01 * book["equity"], (key, book["cash"]))
        self.assertAlmostEqual(self.equity(), 9991.6, delta=0.3)

    def test_outages_do_not_stop_the_accounts(self):
        self.step()
        self.source.offline = {"closes"}  # 月初日线断线：照常记录权益，恢复后再调仓
        self.assertTrue(self.step(days=13))
        self.assertEqual(self.state["month"], "2026-12")
        self.assertTrue(self.state["notes"])
        self.source.offline = {"members"}  # 名单网站断线：沿用上次的名单
        self.step(days=13, hours=1)
        self.assertEqual(self.state["month"], "2027-01")
        self.assertIn("沿用上次的名单", self.state["notes"][0])

    def test_average_is_fetched_again_until_current(self):
        self.step()
        self.state["trend"] = ["2026-12-18", 0.01]  # 停在上周五
        self.assertTrue(compare.outdated(self.state, "2026-12-22"))
        self.state["trend"][0] = "2026-12-21"
        self.assertFalse(compare.outdated(self.state, "2026-12-22"))
        self.assertFalse(compare.outdated({"trend": ["2026-12-24", 0.01]}, "2026-12-25"))
        self.assertTrue(compare.outdated({"trend": ["2026-12-24", 0.01]}, "2026-12-28"))  # 周五是圣诞节：多取一次，不影响结果

    def test_dividend_is_reinvested(self):
        self.step()
        name = NAMES[-1]
        before = self.state["books"]["strong"]["positions"][name]["qty"]
        self.source.actions[name] = ("2026-12-23", 0.98)
        self.step(days=1)
        self.step(days=2)
        self.assertAlmostEqual(self.state["books"]["strong"]["positions"][name]["qty"], before / 0.98)

    def test_missing_data_postpones_and_missing_quote_keeps_value(self):
        self.source.missing = set(NAMES[:20])
        self.assertFalse(self.step())
        self.assertIsNone(self.state["month"])
        self.source.missing = set()
        self.step(hours=1)
        self.source.missing = {NAMES[-1]}
        self.step(hours=2)
        self.assertAlmostEqual(self.state["books"]["strong"]["equity"], 9993, delta=0.2)
        self.assertTrue(self.state["notes"])

    def test_failure_keeps_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "compare.json"
            compare.main(path, NOW, self.source)
            before = path.read_text()

            def broken(symbols):
                raise market.MarketError("断线")
            self.source.quotes = broken
            with self.assertRaises(market.MarketError):
                compare.main(path, NOW + timedelta(hours=1), self.source)
            self.assertEqual(before, path.read_text())


class MembersTest(unittest.TestCase):
    def test_changes_apply_from_their_date(self):
        text = "---\nyear: 2026\ntickers_on_Jan_1:\n" + "".join(f"  - {s}\n" for s in NAMES) + (
            "changes:\n  # 注释\n  \"2026-06-01\":\n    difference:\n      - AA\n    union:\n      - ON  # 安森美\n")
        self.assertIn("AA", compare.parse_members(text, "2026-05-31"))
        later = compare.parse_members(text, "2026-06-01")
        self.assertTrue("ON" in later and "AA" not in later)
        with self.assertRaises(ValueError):
            compare.parse_members("tickers_on_Jan_1:\n  - AA\n", "2026-06-01")


if __name__ == "__main__":
    unittest.main()
