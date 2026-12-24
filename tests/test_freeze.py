import json
import shutil
import tempfile
import unittest
from pathlib import Path

from trader import freeze


class FreezeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        shutil.copy(freeze.ROOT / "config.json", self.root)
        shutil.copytree(freeze.ROOT / "trader", self.root / "trader", ignore=shutil.ignore_patterns("__pycache__"))
        freeze.save("冻结", self.root)

    def edit(self, file, old, new):
        path = self.root / file
        text = path.read_text("utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1), "utf-8")
        return freeze.status(self.root)["changed"]

    def test_words_do_not_count(self):
        self.assertEqual(freeze.status(self.root)["changed"], [])
        self.assertEqual(self.edit("trader/rules.py", "名次换算成 0～1", "换个说法"), [])
        self.assertEqual(self.edit("trader/rules.py", "def change(prices):\n", "def change(prices):\n    # 注释\n\n"), [])

    def test_every_rule_change_is_named(self):
        self.assertEqual(self.edit("trader/rules.py", "TOP, HALF_YEAR = 10, 126", "TOP, HALF_YEAR = 10, 120"), ["rules.py TOP, HALF_YEAR"])
        self.assertEqual(self.edit("trader/rules.py", "momentum[s] > 0.7", "momentum[s] > 0.8"), ["rules.py TOP, HALF_YEAR", "rules.py choose"])
        self.assertIn("config.json leverage", self.edit("config.json", '"leverage": 2', '"leverage": 5'))
        self.assertIn("compare.py SAFE", self.edit("trader/compare.py", 'SAFE = {"steady": 0.5', 'SAFE = {"steady": 0.4'))

    def test_saving_again_records_why(self):
        self.edit("trader/rules.py", "TOP, HALF_YEAR = 10, 126", "TOP, HALF_YEAR = 10, 120")
        freeze.save("修错", self.root)
        self.assertEqual(freeze.status(self.root)["changed"], [])
        last = json.loads((self.root / "freeze.json").read_text("utf-8"))["log"][-1]
        self.assertEqual((last["why"], last["changed"]), ("修错", ["rules.py TOP, HALF_YEAR"]))


if __name__ == "__main__":
    unittest.main()
