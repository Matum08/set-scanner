"""ทดสอบการตัดแท่งระหว่างวัน และการไม่เอาข้อมูลเก่าไปทับหน้าเว็บ: python3 -m pytest tests"""
import json
import os
import sys
import threading
from datetime import datetime
from http.server import HTTPServer, SimpleHTTPRequestHandler
from functools import partial

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scanner"))
import scan  # noqa: E402


def bars(end="2026-12-23", n=5, tz=None):
    idx = pd.bdate_range(end=end, periods=n, tz=tz)
    return pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 1.0}, index=idx)


def test_drop_bar_while_market_open():
    prices = {"A.BK": bars(), "B.BK": bars(end="2026-12-22")}
    out = scan.drop_unfinished_bar(prices, datetime(2026, 12, 23, 10, 30, tzinfo=scan.BKK))
    assert out["A.BK"].index[-1].strftime("%Y-%m-%d") == "2026-12-22"
    assert len(out["B.BK"]) == 5                        # ไม่มีแท่งของวันนี้ ไม่ต้องตัด


def test_keep_bar_after_close():
    prices = {"A.BK": bars()}
    out = scan.drop_unfinished_bar(prices, datetime(2026, 12, 23, 18, 5, tzinfo=scan.BKK))
    assert out["A.BK"].index[-1].strftime("%Y-%m-%d") == "2026-12-23"


def test_drop_bar_tz_aware_index():
    prices = {"A.BK": bars(tz="Asia/Bangkok")}
    out = scan.drop_unfinished_bar(prices, datetime(2026, 12, 23, 9, 0, tzinfo=scan.BKK))
    assert out["A.BK"].index[-1].strftime("%Y-%m-%d") == "2026-12-22"


def serve(folder):
    srv = HTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=folder))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def fake_site(tmp_path, data_date):
    site = tmp_path / "live"
    (site / "data").mkdir(parents=True)
    (site / "data" / "summary.json").write_text(json.dumps({"data_date": data_date, "demo": False}))
    return serve(str(site))


def test_live_data_date(tmp_path, monkeypatch):
    srv = fake_site(tmp_path, "2026-12-22")
    monkeypatch.setenv("SITE_URL", f"http://127.0.0.1:{srv.server_port}/")
    assert scan.live_data_date() == "2026-12-22"
    monkeypatch.setenv("SITE_URL", "http://127.0.0.1:1")   # อ่านไม่ได้ = อัปเดตตามปกติ
    assert scan.live_data_date() is None
    srv.shutdown()


def run_real_path(tmp_path, monkeypatch, live_date):
    """รัน scan.run() ทางเดียวกับของจริง แต่ใช้ข้อมูลจำลองแทน Yahoo"""
    data, names = scan.demo_prices(3)
    monkeypatch.setattr(scan, "get_universe", lambda: dict(names))
    monkeypatch.setattr(scan, "read_list", lambda path: [])
    monkeypatch.setattr(scan, "download_prices", lambda syms: {s: data[s] for s in syms})
    srv = fake_site(tmp_path, live_date)
    monkeypatch.setenv("SITE_URL", f"http://127.0.0.1:{srv.server_port}")
    out_file = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out_file))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    summary = scan.run(str(tmp_path / "out"))
    srv.shutdown()
    return summary, out_file.read_text()


def test_skip_publish_when_older_than_site(tmp_path, monkeypatch):
    summary, out = run_real_path(tmp_path, monkeypatch, "2099-01-01")
    assert out.strip() == "publish=false"


def test_publish_when_same_or_newer(tmp_path, monkeypatch):
    summary, out = run_real_path(tmp_path, monkeypatch, "2000-01-01")
    assert out.strip() == "publish=true"
