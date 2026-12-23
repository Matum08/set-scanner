"""
สแกนหุ้นไทยทั้งตลาดจาก Yahoo Finance แล้วเขียนผลเป็นไฟล์ JSON ให้หน้าเว็บอ่าน

ใช้งาน:
    python scanner/scan.py --out site/data              # สแกนจริง (ต้องต่อเน็ตถึง Yahoo)
    python scanner/scan.py --out site/data --demo 40    # ข้อมูลจำลอง 40 ตัว ไว้ลองหน้าเว็บ
    python scanner/scan.py --out site/data --only KTB,PTT,CPALL   # สแกนเฉพาะบางตัว
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_UNIVERSE = os.path.join(ROOT, "cache", "universe.json")
BKK = timezone(timedelta(hours=7))
CHART_BARS = 260          # จำนวนแท่งที่ส่งไปวาดกราฟในหน้าเว็บ (~1 ปี)
LIQUID_MIN = 5e6          # มูลค่าซื้อขายเฉลี่ย 20 วัน >= 5 ล้านบาท ถือว่าสภาพคล่องพอ
HISTORY = "5y"            # ข้อมูลย้อนหลังที่ใช้ทำ backtest
CLOSE_FINAL_HOUR = 17     # หลัง 17:00 น. ถือว่าแท่งของวันนี้เป็นราคาปิดแล้ว (ตลาดปิด 16:30 น. + ATC)


def log(*a):
    print(datetime.now(BKK).strftime("%H:%M:%S"), *a, flush=True)


def set_output(key: str, val: str):
    """ส่งค่าให้ขั้นถัดไปใน GitHub Actions (steps.<id>.outputs.<key>)"""
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{key}={val}\n")


def drop_unfinished_bar(prices: dict, now: datetime | None = None) -> dict:
    """ถ้ารันตอนตลาดยังเปิด (ก่อน 17:00 น.) Yahoo จะให้แท่งของวันนี้ที่ยังไม่ใช่ราคาปิด จึงตัดแท่งนั้นทิ้ง"""
    now = now or datetime.now(BKK)
    if now.hour >= CLOSE_FINAL_HOUR:
        return prices
    today = now.strftime("%Y-%m-%d")
    out = {}
    for sym, df in prices.items():
        df = df[df.index.strftime("%Y-%m-%d") != today]
        if len(df):
            out[sym] = df
    return out


def live_data_date() -> str | None:
    """วันที่ราคาปิดที่อยู่บนหน้าเว็บตอนนี้ (None ถ้าอ่านไม่ได้ จะอัปเดตหน้าเว็บตามปกติ)"""
    base = os.environ.get("SITE_URL", "").rstrip("/")
    if not base:
        return None
    import urllib.request
    try:
        with urllib.request.urlopen(f"{base}/data/summary.json?v={int(time.time())}", timeout=30) as r:
            s = json.load(r)
        return None if s.get("demo") else s.get("data_date")
    except Exception as e:  # noqa: BLE001
        log(f"อ่านวันที่ข้อมูลบนหน้าเว็บไม่ได้ ({e}) จะอัปเดตหน้าเว็บตามปกติ")
        return None


# ======================================================================================
# 1) รายชื่อหุ้นไทยทั้งหมด
# ======================================================================================
DW_RE = re.compile(r"[A-Z0-9]+\d{2}[CP]\d{4}[A-Z]?")       # Derivative Warrant
DR_RE = re.compile(r"[A-Z]{2,}(80|01|03|06|13|19|23)")     # Depositary Receipt (หุ้นต่างประเทศ)


def keep_symbol(sym: str, name: str = "", qtype: str = "EQUITY") -> bool:
    if not sym.endswith(".BK"):
        return False
    base = sym[:-3]
    if "-" in base:                        # -R (NVDR), -F, -W (วอร์แรนต์), -P (หุ้นบุริมสิทธิ)
        return False
    if qtype and qtype.upper() not in ("EQUITY", ""):
        return False
    if DW_RE.fullmatch(base) or DR_RE.fullmatch(base):
        return False
    if "depositary" in (name or "").lower():
        return False
    return True


def read_list(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.split("#")[0].strip().upper()
        if line:
            out.append(line if line.endswith(".BK") else line + ".BK")
    return out


def universe_from_yahoo() -> dict:
    import yfinance as yf
    from yfinance import EquityQuery

    q = EquityQuery("eq", ["exchange", "SET"])
    found, offset = {}, 0
    for _ in range(20):
        res = yf.screen(q, offset=offset, size=250, sortField="ticker", sortAsc=True)
        quotes = res.get("quotes", []) if isinstance(res, dict) else []
        for x in quotes:
            sym = x.get("symbol", "")
            name = x.get("longName") or x.get("shortName") or ""
            if keep_symbol(sym, name, x.get("quoteType", "EQUITY")):
                found[sym] = name
        if len(quotes) < 250:
            break
        offset += 250
        time.sleep(1)
    return found


def universe_from_set_site() -> dict:
    url = "https://www.set.or.th/dat/eod/listedcompany/static/listedCompanies_en_US.xls"
    tables = pd.read_html(url, header=1)
    found = {}
    for t in tables:
        cols = [str(c).lower() for c in t.columns]
        if "symbol" not in cols:
            continue
        t.columns = cols
        for _, r in t.iterrows():
            sym = f"{str(r['symbol']).strip().upper()}.BK"
            name = str(r.get("company", "")).strip()
            if keep_symbol(sym, name):
                found[sym] = name
    return found


def get_universe() -> dict:
    sources = [("Yahoo screener", universe_from_yahoo), ("เว็บ ตลท.", universe_from_set_site)]
    uni = {}
    for label, fn in sources:
        try:
            got = fn()
            uni.update(got)
            log(f"รายชื่อหุ้นจาก {label}: {len(got)} ตัว")
            if len(uni) >= 300:
                break
        except Exception as e:  # noqa: BLE001
            log(f"ดึงรายชื่อจาก {label} ไม่ได้: {e}")
    if len(uni) < 300 and os.path.exists(CACHE_UNIVERSE):
        cached = json.load(open(CACHE_UNIVERSE, encoding="utf-8"))
        log(f"ใช้รายชื่อที่เก็บไว้จากรอบก่อน: {len(cached)} ตัว")
        uni = {**cached, **uni}
    for sym in read_list(os.path.join(ROOT, "tickers.txt")):
        uni.setdefault(sym, "")
    if len(uni) >= 300:
        os.makedirs(os.path.dirname(CACHE_UNIVERSE), exist_ok=True)
        json.dump(uni, open(CACHE_UNIVERSE, "w", encoding="utf-8"), ensure_ascii=False)
    return uni


# ======================================================================================
# 2) ดึงราคาย้อนหลังจาก Yahoo ทีละชุด
# ======================================================================================
def _split_download(raw, chunk) -> dict:
    out = {}
    if raw is None or raw.empty:
        return out
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        for sym in chunk:
            if sym in lvl0:
                df = raw[sym].copy()
            else:
                continue
            df = df.dropna(subset=["Close"])
            if len(df):
                out[sym] = df
    elif len(chunk) == 1:
        df = raw.dropna(subset=["Close"])
        if len(df):
            out[chunk[0]] = df
    return out


def download_prices(symbols: list[str], chunk_size: int = 80) -> dict:
    import yfinance as yf

    data = {}
    todo = list(symbols)
    for attempt in range(3):
        missing = []
        for i in range(0, len(todo), chunk_size):
            chunk = todo[i: i + chunk_size]
            for tries in range(4):
                try:
                    raw = yf.download(chunk, period=HISTORY, interval="1d", auto_adjust=False,
                                      actions=False, group_by="ticker", threads=True,
                                      progress=False, timeout=30)
                    got = _split_download(raw, chunk)
                    data.update(got)
                    missing += [s for s in chunk if s not in got]
                    break
                except Exception as e:  # noqa: BLE001  (รวมกรณีโดน rate limit)
                    wait = 30 * (tries + 1)
                    log(f"ดาวน์โหลดชุด {i // chunk_size + 1} ไม่สำเร็จ ({e}); รอ {wait} วินาที")
                    time.sleep(wait)
            else:
                missing += chunk
            log(f"รอบ {attempt + 1}: ได้ข้อมูลแล้ว {len(data)}/{len(symbols)} ตัว")
            time.sleep(2)
        if not missing or attempt == 2:
            if missing:
                log(f"ดึงไม่ได้ {len(missing)} ตัว (อาจเลิกซื้อขายแล้ว): {', '.join(missing[:20])}")
            break
        todo = missing
        chunk_size = max(10, chunk_size // 3)
        log(f"ลองดึงตัวที่ขาดอีก {len(todo)} ตัว")
        time.sleep(20)
    return data


def demo_prices(n: int) -> tuple[dict, dict]:
    """ข้อมูลจำลองไว้ลองหน้าเว็บ ไม่ใช่ราคาจริง"""
    rng = np.random.default_rng(42)
    data, names = {}, {}
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=1230)
    for k in range(n):
        m = len(idx)
        drift = np.repeat(rng.normal(0.0002, 0.0025, m // 50 + 1), 50)[:m]
        r = drift + rng.normal(0, rng.uniform(0.01, 0.03), m)
        close = rng.uniform(2, 150) * np.exp(np.cumsum(r))
        open_ = close * np.exp(rng.normal(0, 0.006, m))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.008, m)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.008, m)))
        vol = rng.lognormal(rng.uniform(11, 16), 0.5, m)
        sym = f"DEMO{k + 1:02d}.BK"
        data[sym] = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)
        names[sym] = f"หุ้นจำลอง {k + 1}"
    return data, names


# ======================================================================================
# 3) วิเคราะห์ + เขียนไฟล์
# ======================================================================================
def clean(o):
    """แปลง NaN/inf/numpy ให้เป็น JSON ที่เบราว์เซอร์อ่านได้"""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 5)
    return o


def pool_stats(results, keep, key="trades") -> dict:
    out = {}
    for cap in core.CFG.stop_caps:
        trades = [t for sym, r in results.items() if keep(sym, r) for t in r[key][cap]]
        out[core.cap_key(cap)] = core.summarize(trades)
    return out


def best_from_pool(pool: dict):
    best, val = None, None
    for cap in core.CFG.stop_caps:
        s = pool[core.cap_key(cap)]
        if s.get("n", 0) and (val is None or s["avg"] > val + 1e-12):
            best, val = cap, s["avg"]
    return best


def trade_rows(d, trades):
    idx = d.index
    return [{
        "in": idx[t.entry_i].strftime("%Y-%m-%d"), "out": idx[t.exit_i].strftime("%Y-%m-%d"),
        "entry": round(t.entry, 3), "exit": round(t.exit, 3), "ret": t.ret,
        "why": t.reason, "rec": t.recovered,
    } for t in trades]


def run(out_dir: str, demo: int = 0, only: list[str] | None = None):
    t0 = time.time()
    if demo:
        prices, names = demo_prices(demo)
    else:
        if only:
            names = {s if s.endswith(".BK") else s + ".BK": "" for s in only}
        else:
            names = get_universe()
        for sym in read_list(os.path.join(ROOT, "watchlist.txt")):
            names.setdefault(sym, "")
        if not names:
            raise SystemExit("ไม่ได้รายชื่อหุ้นเลย: ตรวจการเชื่อมต่อหรือใส่รายชื่อใน tickers.txt")
        log(f"เริ่มดึงราคา {len(names)} ตัว")
        prices = download_prices(sorted(names))
        n_before = sum(len(df) for df in prices.values())
        prices = drop_unfinished_bar(prices)
        if sum(len(df) for df in prices.values()) < n_before:
            log("รันตอนตลาดยังไม่ปิด: ตัดแท่งราคาระหว่างวันของวันนี้ทิ้ง ใช้ราคาปิดล่าสุดแทน")

    results = {}
    for sym, df in prices.items():
        try:
            r = core.analyze(df[["Open", "High", "Low", "Close", "Volume"]])
        except Exception as e:  # noqa: BLE001
            log(f"วิเคราะห์ {sym} ไม่ได้: {e}")
            continue
        if r:
            results[sym] = r
    log(f"วิเคราะห์ได้ {len(results)} ตัว")
    if not results:
        raise SystemExit("ไม่มีหุ้นที่วิเคราะห์ได้")

    # วันที่ของข้อมูลส่วนใหญ่ (ตัวที่ข้อมูลเก่ากว่านี้ เช่น โดนพักการซื้อขาย จะติดป้ายไว้)
    dates = pd.Series([r["summary"]["date"] for r in results.values()])
    data_date = dates.mode().iloc[0]

    # ผล backtest รวมทั้งตลาด แล้วใช้เพดานที่ดีที่สุดกับหุ้นที่มีเทรดย้อนหลังน้อย
    pool_all = pool_stats(results, lambda s, r: True)
    pool_liq = pool_stats(results, lambda s, r: r["summary"]["val20"] >= LIQUID_MIN)
    is_liq = lambda s, r: r["summary"]["val20"] >= LIQUID_MIN  # noqa: E731
    pool_f_all = pool_stats(results, lambda s, r: True, key="trades_f")
    pool_f_liq = pool_stats(results, is_liq, key="trades_f")
    market_best = best_from_pool(pool_liq) or best_from_pool(pool_all) or core.CFG.stop_caps[0]
    for r in results.values():
        if not r["summary"]["best_cap_own"]:
            core.finalize(r["summary"], market_best)

    os.makedirs(os.path.join(out_dir, "s"), exist_ok=True)
    rows = []
    for sym, r in sorted(results.items()):
        s = r["summary"]
        code = sym[:-3]
        bt = s["bt"][str(s["best_cap"])]
        rows.append({
            "sym": code, "name": names.get(sym, ""), "date": s["date"], "stale": s["date"] != data_date,
            "close": s["close"], "chg": s["chg"], "trend": s["trend"], "score": s["score"],
            "signal": s["signal"], "verdict": s["verdict"], "why": s["verdict_why"],
            "xp": s["xp_tick"], "xp_pct": s["xp_pct"],
            "rsi": s["rsi"], "vr": s["vol_ratio"], "val20": s["val20"],
            "support": s["support"], "stop": s["stop"], "stop_pct": s["stop_pct"],
            "target": s["target"], "target_pct": s["target_pct"], "cap": s["best_cap"],
            "own": s["best_cap_own"], "bt_n": bt.get("n", 0), "bt_win": bt.get("win"),
            "bt_avg": bt.get("avg"), "bt_rec": bt.get("recovered"),
            "holding": s["open_trade"] is not None,
        })
        d = r["d"].iloc[-CHART_BARS:]
        detail = {
            "sym": code, "name": names.get(sym, ""), "summary": s,
            "bars": {
                "t": [x.strftime("%Y-%m-%d") for x in d.index],
                "o": d["Open"].round(3).tolist(), "h": d["High"].round(3).tolist(),
                "l": d["Low"].round(3).tolist(), "c": d["Close"].round(3).tolist(),
                "v": d["Volume"].round(0).tolist(),
                "ef": d["ema_f"].round(3).tolist(), "es": d["ema_s"].round(3).tolist(),
                "em": d["ema_m"].round(3).tolist(), "el": d["ema_l"].round(3).tolist(),
            },
            "trades": {core.cap_key(c): trade_rows(r["d"], r["trades"][c]) for c in core.CFG.stop_caps},
        }
        with open(os.path.join(out_dir, "s", f"{code}.json"), "w", encoding="utf-8") as f:
            json.dump(clean(detail), f, ensure_ascii=False, separators=(",", ":"))

    cfg = core.CFG
    summary = {
        "generated": datetime.now(BKK).strftime("%Y-%m-%d %H:%M"),
        "data_date": data_date,
        "demo": bool(demo),
        "count": len(rows),
        "history": HISTORY,
        "liquid_min": LIQUID_MIN,
        "market": {"all": pool_all, "liquid": pool_liq, "best_cap": int(round(market_best * 100)),
                   "buy_all": pool_f_all, "buy_liquid": pool_f_liq},
        "config": {
            "ema_fast": cfg.ema_fast, "ema_slow": cfg.ema_slow, "ema_mid": cfg.ema_mid, "ema_long": cfg.ema_long,
            "vol_confirm": cfg.vol_confirm, "max_hold": cfg.max_hold, "recover_window": cfg.recover_window,
            "cost_per_side": cfg.cost_per_side, "near_cross_pct": cfg.near_cross_pct, "rr": cfg.rr_target,
            "verdict_min_score": cfg.verdict_min_score,
            "caps": [core.cap_key(c) for c in cfg.stop_caps], "support_lookback": cfg.support_lookback,
        },
        "stocks": rows,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(clean(summary), f, ensure_ascii=False, separators=(",", ":"))
    log(f"เสร็จ: {len(rows)} ตัว ข้อมูลวันที่ {data_date} ใช้เวลา {time.time() - t0:.0f} วินาที")
    report(summary, names)

    # รอบดึกบางครั้ง Yahoo ส่งข้อมูลที่ขาดวันล่าสุดมา ห้ามเอาข้อมูลเก่าไปทับของใหม่บนหน้าเว็บ
    publish = "true"
    if not demo and not only:
        live = live_data_date()
        if live and data_date < live:
            log(f"ไม่อัปเดตหน้าเว็บ: ข้อมูลรอบนี้ ({data_date}) เก่ากว่าที่อยู่บนเว็บ ({live})")
            publish = "false"
    set_output("publish", publish)
    return summary


def report(summary, names):
    """สรุปผลลง log และหน้า Summary ของ GitHub Actions"""
    lines = [f"## สแกนหุ้นไทย {summary['data_date']} ({summary['count']} ตัว)", "",
             "| คัทไม่เกิน | เทรด | ชนะ | เฉลี่ย/ครั้ง | ขาดทุนเฉลี่ย | โดนคัท | คัทแล้วเด้ง |", "|---|---|---|---|---|---|---|"]
    pool = summary["market"]["liquid"]
    for cap, x in pool.items():
        if x.get("n"):
            rec = f"{x['recovered']:.0%}" if x.get("recovered") is not None else "-"
            lines.append(f"| {cap}% | {x['n']} | {x['win']:.0%} | {x['avg']:+.2%} | {x['avg_loss']:+.1%} | {x['stopped']:.0%} | {rec} |")
    lines.append(f"\nเพดานที่ดีที่สุดของทั้งตลาด: {summary['market']['best_cap']}%")
    lines += ["", "### เฉพาะคำตัดสิน \"ซื้อ\" (สัญญาณ + แนวโน้มดี + คะแนนผ่าน)", "",
              "| คัทไม่เกิน | เทรด | ชนะ | เฉลี่ย/ครั้ง | ขาดทุนเฉลี่ย | โดนคัท | คัทแล้วเด้ง |", "|---|---|---|---|---|---|---|"]
    for cap, x in summary["market"]["buy_liquid"].items():
        if x.get("n"):
            rec = f"{x['recovered']:.0%}" if x.get("recovered") is not None else "-"
            lines.append(f"| {cap}% | {x['n']} | {x['win']:.0%} | {x['avg']:+.2%} | {x['avg_loss']:+.1%} | {x['stopped']:.0%} | {rec} |")
    ver = pd.Series([r["verdict"] for r in summary["stocks"]]).value_counts().to_dict()
    lines.append(f"\nคำตัดสินวันนี้: {ver}")
    sig = pd.Series([r["signal"] for r in summary["stocks"]]).value_counts().to_dict()
    lines.append(f"\nสัญญาณวันนี้: {sig}")
    buys = [r for r in summary["stocks"] if r["signal"] == "buy" and r["val20"] >= LIQUID_MIN]
    lines.append(f"\nสัญญาณซื้อ (สภาพคล่อง >= {LIQUID_MIN / 1e6:.0f} ล้าน): " + ", ".join(r["sym"] for r in buys[:40]))
    watch = {s[:-3] for s in read_list(os.path.join(ROOT, "watchlist.txt"))}
    for r in summary["stocks"]:
        if r["sym"] in watch:
            lines.append(f"\n{r['sym']}: [{r['verdict']}] {r['why']} | ปิด {r['close']} {TREND_LOG.get(r['trend'], r['trend'])} คะแนน {r['score']} "
                         f"สัญญาณ {r['signal']} ราคาตัด {r['xp']} ({r['xp_pct']:+.1%}) แนวรับ {r['support']} "
                         f"คัท {r['stop']} ({r['stop_pct']:+.1%}, เพดาน {r['cap']}%) เป้า {r['target']} "
                         f"ย้อนหลัง {r['bt_n']} ครั้ง ชนะ {r['bt_win']} เฉลี่ย {r['bt_avg']}")
    odd = [r["sym"] for r in summary["stocks"] if not names.get(r["sym"] + ".BK")]
    lines.append(f"\nไม่มีชื่อบริษัท {len(odd)} ตัว")
    text = "\n".join(lines)
    print(text, flush=True)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


TREND_LOG = core.TREND_TH


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "site", "data"))
    ap.add_argument("--demo", type=int, default=0, help="ใช้ข้อมูลจำลองกี่ตัว (0 = ข้อมูลจริง)")
    ap.add_argument("--only", default="", help="สแกนเฉพาะหุ้นที่ระบุ คั่นด้วย , เช่น KTB,PTT")
    a = ap.parse_args()
    run(a.out, demo=a.demo, only=[x.strip().upper() for x in a.only.split(",") if x.strip()] or None)
