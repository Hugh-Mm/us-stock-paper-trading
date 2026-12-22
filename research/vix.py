"""VIX 收盘价，来自美联储 FRED，通常晚一到两个交易日更新。"""
import csv
import urllib.request

import pandas as pd

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS&cosd={}"


def read_vix(start="2009-12-01", path=None):
    if path and path.exists():
        text = path.read_text()
    else:
        with urllib.request.urlopen(URL.format(start), timeout=30) as response:
            text = response.read().decode()
        if path:
            path.write_text(text)
    return pd.Series({r[0]: float(r[1]) for r in list(csv.reader(text.splitlines()))[1:] if r[1] not in ("", ".")})
