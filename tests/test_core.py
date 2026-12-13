"""ทดสอบแกนคำนวณด้วยข้อมูลจำลอง: python3 -m pytest tests  (หรือ python3 tests/test_core.py)"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scanner"))
import core  # noqa: E402


def synth(n=1300, seed=1, start=20.0):
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.normal(0, 0.002, n // 60 + 1), 60)[:n]   # ช่วงขาขึ้น/ขาลงสลับกัน
    r = drift + rng.normal(0, 0.018, n)
    close = start * np.exp(np.cumsum(r))
    open_ = close * np.exp(rng.normal(0, 0.006, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.008, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.008, n)))
    vol = rng.lognormal(13, 0.5, n)
    idx = pd.bdate_range("2021-01-04", periods=n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)


def test_ticks():
    assert core.tick_size(1.5) == 0.01 and core.tick_size(15) == 0.10 and core.tick_size(450) == 2.0
    assert core.tick_down(15.27) == 15.2 and core.tick_up(15.21) == 15.3
    assert core.tick_up(15.2) == 15.2


def test_cross_price_is_exact():
    df = synth(400, seed=3)
    d = core.add_indicators(df)
    for t in range(100, 390, 7):
        ef, es = d["ema_f"].iloc[t], d["ema_s"].iloc[t]
        xp = core.cross_price(ef, es)
        af, as_ = 2 / 13, 2 / 27
        for p, want_above in ((xp * 1.0001, True), (xp * 0.9999, False)):
            nf, ns = af * p + (1 - af) * ef, as_ * p + (1 - as_) * es
            assert (nf > ns) == want_above


def test_stops_respect_caps_and_ticks():
    for entry in (1.37, 8.4, 15.3, 142.5):
        st = core.stop_levels(entry * 0.5, entry)  # แนวรับลึก 50% -> ต้องโดนบีบตามเพดาน
        for cap, v in st.items():
            assert v["clamped"] and v["stop"] < entry
            assert v["pct"] >= -cap - 1e-9
        st = core.stop_levels(entry * 0.95, entry)  # แนวรับตื้น -> ใช้แนวรับทุกเพดาน
        assert all(not v["clamped"] for v in st.values())
        assert len({v["stop"] for v in st.values()}) == 1


def test_backtest_sanity():
    df = synth(1300, seed=7)
    res = core.analyze(df)
    s = res["summary"]
    for cap in ("10", "20", "30"):
        assert s["bt"][cap]["n"] > 5
    # ทุกเพดานใช้ชุดสัญญาณเดียวกัน
    entries = [[t.entry_i for t in res["trades"][c]] for c in core.CFG.stop_caps]
    assert entries[0] == entries[1] == entries[2]
    for cap, trades in res["trades"].items():
        for tr in trades:
            assert tr.exit_i >= tr.entry_i
            if tr.reason == "stop":
                assert tr.ret >= -cap - 0.03  # ขาดทุนไม่เกินเพดาน + ค่าคอม (+ เปิดกระโดดได้บ้าง)
    # เพดานกว้างโดนคัทน้อยกว่าหรือเท่ากับเพดานแคบ
    assert s["bt"]["30"]["stopped"] <= s["bt"]["10"]["stopped"] + 1e-9
    assert s["stop"] < s["close"] and s["signal"] in core.SIGNAL_TH and s["trend"] in core.TREND_TH


def test_no_lookahead():
    """ผลวิเคราะห์ ณ วัน t ต้องไม่เปลี่ยนเมื่อมีข้อมูลหลังวัน t เพิ่มเข้ามา"""
    df = synth(900, seed=11)
    cut = 700
    a = core.analyze(df.iloc[:cut])
    b_d = core.add_indicators(df)
    t = cut - 1
    sup_a, _ = core.find_support(a["d"], t, a["summary"]["close"])
    sup_b, _ = core.find_support(b_d, t, a["summary"]["close"])
    assert sup_a == sup_b
    # เทรดที่ปิดแล้วก่อนวัน cut ต้องเหมือนกัน
    full = core.analyze(df)
    for cap in core.CFG.stop_caps:
        early_a = [(x.entry_i, x.exit_i, round(x.ret, 9)) for x in a["trades"][cap]]
        early_b = [(x.entry_i, x.exit_i, round(x.ret, 9)) for x in full["trades"][cap] if x.exit_i < cut]
        assert early_a[: len(early_b)] == early_b[: len(early_a)]


def test_verdicts():
    base = {"xp_tick": 10.0}
    cases = [
        ({"signal": "buy", "trend": "up", "score": 60}, "buy"),
        ({"signal": "buy", "trend": "down", "score": 60}, "avoid"),
        ({"signal": "buy", "trend": "recovering", "score": 40}, "avoid"),
        ({"signal": "near", "trend": "up", "score": 55}, "wait"),
        ({"signal": "buy_weak", "trend": "recovering", "score": 70}, "wait"),
        ({"signal": "hold", "trend": "up", "score": 80}, "hold"),
        ({"signal": "hold", "trend": "down", "score": 20}, "sell"),
        ({"signal": "warn", "trend": "sideways", "score": 40}, "prep_sell"),
        ({"signal": "sell", "trend": "up", "score": 60}, "sell"),
        ({"signal": "none", "trend": "down", "score": 0}, "avoid"),
    ]
    for s, want in cases:
        got = core.decide({**base, **s})["verdict"]
        assert got == want, (s, got, want)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
