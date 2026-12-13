"""
แกนคำนวณของระบบสแกนหุ้น: อินดิเคเตอร์, แนวโน้ม, สัญญาณ EMA, แนวรับ/จุดคัท และ backtest
ทุกฟังก์ชันรับ DataFrame ราคารายวัน (คอลัมน์ Open High Low Close Volume, index เป็นวันที่)
ไม่มีการดึงข้อมูลจากเน็ตในไฟล์นี้ จึงทดสอบกับข้อมูลจำลองได้
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------------------
# ค่าตั้งต้นของระบบ (แก้ได้ที่นี่ที่เดียว)
# --------------------------------------------------------------------------------------
@dataclass
class Config:
    ema_fast: int = 12            # EMA เส้นเร็ว (เส้นตัด)
    ema_slow: int = 26            # EMA เส้นช้า (เส้นตัด)
    ema_mid: int = 50             # EMA กลาง ใช้ดูแนวโน้ม
    ema_long: int = 200           # EMA ยาว ใช้ดูแนวโน้มใหญ่
    vol_avg: int = 20             # วันที่ใช้เฉลี่ยวอลุ่ม
    vol_confirm: float = 1.0      # วอลุ่มวันตัดต้อง >= ค่าเฉลี่ย x เท่านี้ ถึงจะนับเป็นสัญญาณซื้อ
    rsi_n: int = 14
    atr_n: int = 14
    pivot_k: int = 3              # จุดต่ำสุด (แนวรับ) ต้องต่ำกว่าแท่งซ้ายขวาข้างละกี่แท่ง
    support_lookback: int = 60    # มองหาแนวรับย้อนหลังกี่วัน
    resist_lookback: int = 60     # มองหาแนวต้านย้อนหลังกี่วัน
    stop_caps: tuple = (0.10, 0.20, 0.30)  # เพดานจุดคัท: แนวรับต้องห่างจากราคาซื้อไม่เกินนี้
    max_hold: int = 40            # ถือนานสุดกี่วันทำการ (~8 สัปดาห์) ถ้ายังไม่มีสัญญาณขาย
    recover_window: int = 20      # หลังโดนคัท ดูต่ออีกกี่วันว่าราคาเด้งกลับเหนือราคาซื้อไหม
    cost_per_side: float = 0.002  # ค่าคอม+VAT+ราคาคลาด ต่อขา (ซื้อหรือขาย) ประมาณ 0.2%
    near_cross_pct: float = 0.03  # ราคาที่ต้องปิดเพื่อให้ EMA ตัด ห่างจากราคาปัจจุบันไม่เกิน 3% = "ใกล้ตัด"
    rr_target: float = 2.0        # เป้าขาย = ระยะคัท x เท่านี้ (R:R 1:2)
    min_trades_for_own_pick: int = 5  # หุ้นที่มีเทรดย้อนหลังน้อยกว่านี้ ใช้เพดานคัทที่ดีที่สุดของทั้งตลาดแทน
    verdict_min_score: int = 50   # คำตัดสิน "ซื้อ" ต้องมีคะแนนแนวโน้มอย่างน้อยเท่านี้


CFG = Config()


# --------------------------------------------------------------------------------------
# ช่วงราคา (tick size) ของตลาดหลักทรัพย์ฯ
# --------------------------------------------------------------------------------------
def tick_size(p: float) -> float:
    if p < 2:
        return 0.01
    if p < 5:
        return 0.02
    if p < 10:
        return 0.05
    if p < 25:
        return 0.10
    if p < 100:
        return 0.25
    if p < 200:
        return 0.50
    if p < 400:
        return 1.00
    return 2.00


def tick_down(p: float) -> float:
    t = tick_size(p)
    return round(math.floor(p / t + 1e-9) * t, 2)


def tick_up(p: float) -> float:
    t = tick_size(p)
    return round(math.ceil(p / t - 1e-9) * t, 2)


# --------------------------------------------------------------------------------------
# อินดิเคเตอร์
# --------------------------------------------------------------------------------------
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def add_indicators(df: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    d = df.copy()
    c, h, l = d["Close"], d["High"], d["Low"]
    d["ema_f"] = ema(c, cfg.ema_fast)
    d["ema_s"] = ema(c, cfg.ema_slow)
    d["ema_m"] = ema(c, cfg.ema_mid)
    d["ema_l"] = ema(c, cfg.ema_long)
    d["macd_hist"] = (d["ema_f"] - d["ema_s"]) - ema(d["ema_f"] - d["ema_s"], 9)
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    d["atr"] = wilder(tr, cfg.atr_n)
    delta = c.diff()
    gain = wilder(delta.clip(lower=0), cfg.rsi_n)
    loss = wilder((-delta).clip(lower=0), cfg.rsi_n)
    rs = gain / loss.replace(0, np.nan)
    d["rsi"] = (100 - 100 / (1 + rs)).fillna(100.0).where(loss.notna(), np.nan)
    d["vol_avg"] = d["Volume"].rolling(cfg.vol_avg, min_periods=5).mean()
    d["vol_ratio"] = d["Volume"] / d["vol_avg"].shift(1)  # เทียบกับค่าเฉลี่ย 20 วันก่อนหน้า
    d["value"] = d["Close"] * d["Volume"]                  # มูลค่าซื้อขายโดยประมาณ (บาท)
    above = d["ema_f"] > d["ema_s"]
    d["cross_up"] = above & ~above.shift(1, fill_value=True)
    d["cross_dn"] = ~above & above.shift(1, fill_value=False)
    d["buy_sig"] = d["cross_up"] & (d["vol_ratio"] >= cfg.vol_confirm)
    # คะแนนแนวโน้มและตัวกรองแนวโน้ม คำนวณทุกวัน (ใช้ทดสอบย้อนหลังคำตัดสิน "ซื้อ")
    m, lg = d["ema_m"], d["ema_l"]
    d["slope50"] = m - m.shift(10)
    macd_up = d["macd_hist"] > d["macd_hist"].shift(1)
    up_day = c > c.shift(1)
    d["score"] = (20 * (c > lg) + 15 * (m > lg) + 15 * (c > m) + 15 * (d["ema_f"] > d["ema_s"])
                  + 10 * (d["slope50"] > 0) + 10 * macd_up + 10 * d["rsi"].between(50, 70)
                  + 5 * (up_day & (d["vol_ratio"] >= 1))).astype(int)
    d["trend_ok"] = (c > m) & (((m > lg) & (d["slope50"] > 0)) | (m <= lg))
    d["buy_f"] = d["buy_sig"] & d["trend_ok"] & (d["score"] >= cfg.verdict_min_score)
    # จุดต่ำสุดเฉพาะที่ (pivot low) และจุดสูงสุดเฉพาะที่ (pivot high)
    k = cfg.pivot_k
    w = 2 * k + 1
    d["piv_lo"] = l == l.rolling(w, center=True, min_periods=w).min()
    d["piv_hi"] = h == h.rolling(w, center=True, min_periods=w).max()
    return d


# --------------------------------------------------------------------------------------
# ราคาที่ต้องปิดพรุ่งนี้ เพื่อให้ EMA เร็วตัด EMA ช้า
# --------------------------------------------------------------------------------------
def cross_price(ema_f_now: float, ema_s_now: float, cfg: Config = CFG) -> float:
    """EMA วันพรุ่งนี้ = a*P + (1-a)*EMA วันนี้  ->  หา P ที่ทำให้สองเส้นเท่ากัน"""
    af = 2.0 / (cfg.ema_fast + 1)
    as_ = 2.0 / (cfg.ema_slow + 1)
    return ((1 - as_) * ema_s_now - (1 - af) * ema_f_now) / (af - as_)


# --------------------------------------------------------------------------------------
# แนวรับ / แนวต้าน (ไม่ใช้ข้อมูลอนาคต: จุดต่ำสุดต้องยืนยันแล้ว pivot_k แท่ง)
# --------------------------------------------------------------------------------------
def find_support(d: pd.DataFrame, t: int, ref: float, cfg: Config = CFG):
    """แนวรับ = จุดต่ำสุดเฉพาะที่ล่าสุดที่ต่ำกว่าราคาอ้างอิง ภายใน support_lookback วัน
    ถ้าไม่มี ใช้ราคาต่ำสุด 20 วัน"""
    low = d["Low"].values
    piv = d["piv_lo"].values
    last_confirmed = t - cfg.pivot_k
    start = max(0, t - cfg.support_lookback)
    for i in range(last_confirmed, start - 1, -1):
        if piv[i] and low[i] < ref:
            return float(low[i]), "swing"
    lo20 = float(np.nanmin(low[max(0, t - 19): t + 1]))
    if lo20 < ref:
        return lo20, "low20"
    return None, None


def find_resistance(d: pd.DataFrame, t: int, ref: float, cfg: Config = CFG):
    """แนวต้าน = จุดสูงสุดเฉพาะที่ที่ใกล้ที่สุดเหนือราคา ภายใน resist_lookback วัน; ไม่มีก็ใช้ high 1 ปี"""
    high = d["High"].values
    piv = d["piv_hi"].values
    last_confirmed = t - cfg.pivot_k
    start = max(0, t - cfg.resist_lookback)
    cands = [high[i] for i in range(start, last_confirmed + 1) if piv[i] and high[i] > ref]
    if cands:
        return float(min(cands))
    hi = float(np.nanmax(high[max(0, t - 249): t + 1]))
    return hi if hi > ref else None


def stop_levels(support: float | None, entry: float, cfg: Config = CFG) -> dict:
    """จุดคัทของแต่ละเพดาน: ใต้แนวรับ 1 ช่องราคา แต่ไม่ลึกกว่า entry x (1 - เพดาน)"""
    out = {}
    sup_stop = None
    if support is not None and support < entry:
        sup_stop = round(tick_down(support) - tick_size(support), 2)
    for cap in cfg.stop_caps:
        cap_price = tick_up(entry * (1 - cap))
        if sup_stop is not None and sup_stop >= cap_price:
            stop, clamped = sup_stop, False
        else:
            stop, clamped = cap_price, True
        out[cap] = {"stop": stop, "pct": stop / entry - 1, "clamped": clamped}
    return out


# --------------------------------------------------------------------------------------
# Backtest: สัญญาณซื้อ = EMA เร็วตัดขึ้น + วอลุ่มยืนยัน, ซื้อที่ราคาเปิดวันรุ่งขึ้น
# ออกเมื่อ (1) หลุดจุดคัท (2) EMA ตัดลง -> ขายราคาเปิดวันรุ่งขึ้น (3) ครบ max_hold วัน
# ทดสอบทุกเพดานคัทด้วยชุดสัญญาณเดียวกัน เพื่อเทียบผลของเพดานอย่างเดียว
# --------------------------------------------------------------------------------------
@dataclass
class Trade:
    entry_i: int
    exit_i: int
    entry: float
    exit: float
    ret: float
    reason: str          # stop / signal / time
    recovered: bool | None = None  # โดนคัทแล้วเด้งกลับเหนือราคาซื้อภายใน recover_window วันไหม


def backtest(d: pd.DataFrame, cfg: Config = CFG, warmup: int | None = None, entry_col: str = "buy_sig"):
    o = d["Open"].values
    h = d["High"].values
    l = d["Low"].values
    c = d["Close"].values
    buy = d[entry_col].values
    xdn = d["cross_dn"].values
    n = len(d)
    if warmup is None:
        warmup = min(cfg.ema_slow * 2, max(n - 2, 0))
    results = {cap: [] for cap in cfg.stop_caps}
    open_pos = {}
    cost = 2 * cfg.cost_per_side

    t = warmup
    while t < n - 1:
        if not buy[t] or not (o[t + 1] > 0):
            t += 1
            continue
        e_i = t + 1
        entry = float(o[e_i])
        support, _ = find_support(d, t, entry, cfg)
        stops = stop_levels(support, entry, cfg)
        last_exit = e_i
        for cap in cfg.stop_caps:
            stop = stops[cap]["stop"]
            exit_i, exit_px, reason = None, None, None
            j = e_i
            while j < n:
                if j > e_i and o[j] <= stop:          # เปิดกระโดดต่ำกว่าจุดคัท
                    exit_i, exit_px, reason = j, float(o[j]), "stop"
                    break
                if l[j] <= stop:
                    exit_i, exit_px, reason = j, float(stop), "stop"
                    break
                if xdn[j]:
                    if j + 1 < n:
                        exit_i, exit_px, reason = j + 1, float(o[j + 1]), "signal"
                    break
                if j - e_i + 1 >= cfg.max_hold:
                    exit_i, exit_px, reason = j, float(c[j]), "time"
                    break
                j += 1
            if exit_i is None:
                open_pos[cap] = {"entry_i": e_i, "entry": entry, "stop": stop}
                last_exit = max(last_exit, n - 1)
                continue
            r = exit_px / entry - 1 - cost
            tr = Trade(e_i, exit_i, entry, exit_px, r, reason)
            if reason == "stop":
                w_end = min(n, exit_i + 1 + cfg.recover_window)
                if exit_i + 1 < n:
                    tr.recovered = bool(np.nanmax(c[exit_i + 1: w_end]) > entry) if w_end > exit_i + 1 else None
            results[cap].append(tr)
            last_exit = max(last_exit, exit_i)
        # สัญญาณซื้อถัดไปต้องมาหลังจากทุกเพดานออกจากสถานะแล้ว (ใช้ชุดเทรดเดียวกันทุกเพดาน)
        t = max(t + 1, last_exit)
    return results, open_pos


def summarize(trades: list[Trade]) -> dict:
    n = len(trades)
    if n == 0:
        return {"n": 0}
    r = np.array([t.ret for t in trades])
    wins, losses = r[r > 0], r[r <= 0]
    stopped = [t for t in trades if t.reason == "stop"]
    rec_known = [t for t in stopped if t.recovered is not None]
    gross_loss = -losses.sum()
    return {
        "n": n,
        "win": float((r > 0).mean()),
        "avg": float(r.mean()),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "pf": float(wins.sum() / gross_loss) if gross_loss > 0 else None,
        "worst": float(r.min()),
        "best": float(r.max()),
        "total": float(np.prod(1 + r) - 1),
        "stopped": len(stopped) / n,
        "recovered": (sum(t.recovered for t in rec_known) / len(rec_known)) if rec_known else None,
        "n_stopped": len(stopped),
        "hold": float(np.mean([t.exit_i - t.entry_i + 1 for t in trades])),
    }


def pick_best_cap(stats_by_cap: dict, cfg: Config = CFG):
    """เลือกเพดานที่ค่าเฉลี่ยกำไรต่อเทรด (expectancy) สูงสุด; ถ้าเท่ากันเลือกเพดานที่แคบกว่า"""
    best, best_val = None, None
    for cap in cfg.stop_caps:
        s = stats_by_cap.get(cap, {})
        if s.get("n", 0) < cfg.min_trades_for_own_pick:
            return None
        if best_val is None or s["avg"] > best_val + 1e-12:
            best, best_val = cap, s["avg"]
    return best


# --------------------------------------------------------------------------------------
# วิเคราะห์ภาวะล่าสุดของหุ้น 1 ตัว
# --------------------------------------------------------------------------------------
TREND_TH = {
    "up": "ขาขึ้น",
    "recovering": "เริ่มฟื้นตัว",
    "sideways": "ไซด์เวย์",
    "weakening": "เริ่มอ่อนตัว",
    "down": "ขาลง",
}

SIGNAL_TH = {
    "buy": "ซื้อ: EMA ตัดขึ้น",
    "buy_weak": "EMA ตัดขึ้น (วอลุ่มอ่อน)",
    "near": "ใกล้ตัดขึ้น",
    "hold": "ถือ: EMA เร็วอยู่เหนือ",
    "warn": "ระวัง: ใกล้ตัดลง",
    "sell": "ขาย: EMA ตัดลง",
    "none": "ยังไม่มีสัญญาณ",
}


def classify_trend(row, slope50: float) -> str:
    c, m, lg = row["Close"], row["ema_m"], row["ema_l"]
    if np.isnan(lg):
        lg = m
    if c > m > lg and slope50 > 0:
        return "up"
    if c < m < lg and slope50 < 0:
        return "down"
    if c > m and m <= lg:
        return "recovering"
    if c < m and m >= lg:
        return "weakening"
    return "sideways"


def trend_score(row, slope50: float, macd_rising: bool, up_day: bool) -> tuple[int, list]:
    """คะแนนแนวโน้ม 0-100 พร้อมรายละเอียดแต่ละข้อ (โปร่งใส ไม่ใช่กล่องดำ)"""
    items = []

    def add(label, ok, pts):
        items.append({"label": label, "ok": bool(ok), "pts": pts if ok else 0, "max": pts})

    rsi = row["rsi"]
    add(f"ราคาอยู่เหนือ EMA{CFG.ema_long}", row["Close"] > row["ema_l"], 20)
    add(f"EMA{CFG.ema_mid} อยู่เหนือ EMA{CFG.ema_long}", row["ema_m"] > row["ema_l"], 15)
    add(f"ราคาอยู่เหนือ EMA{CFG.ema_mid}", row["Close"] > row["ema_m"], 15)
    add(f"EMA{CFG.ema_fast} อยู่เหนือ EMA{CFG.ema_slow}", row["ema_f"] > row["ema_s"], 15)
    add(f"EMA{CFG.ema_mid} ชี้ขึ้น (10 วัน)", slope50 > 0, 10)
    add("MACD histogram เพิ่มขึ้น", macd_rising, 10)
    add("RSI 50–70 (มีแรงแต่ยังไม่ร้อนเกิน)", 50 <= rsi <= 70, 10)
    add("วันล่าสุดปิดบวก + วอลุ่มเกินค่าเฉลี่ย", up_day and row["vol_ratio"] >= 1, 5)
    score = int(sum(i["pts"] for i in items))
    return score, items


def analyze(df: pd.DataFrame, cfg: Config = CFG, market_best_cap: float | None = None) -> dict | None:
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["Close"] > 0) & (df["High"] >= df["Low"])]
    if len(df) < 60:
        return None
    d = add_indicators(df, cfg)
    n = len(d)
    t = n - 1
    row = d.iloc[t]
    prev = d.iloc[t - 1]
    close = float(row["Close"])
    slope50 = float(row["ema_m"] - d["ema_m"].iloc[max(0, t - 10)])
    macd_rising = bool(row["macd_hist"] > prev["macd_hist"])
    up_day = bool(close > prev["Close"])

    trend = classify_trend(row, slope50)
    score, score_items = trend_score(row, slope50, macd_rising, up_day)

    # ---- สัญญาณ EMA ----
    ef, es = float(row["ema_f"]), float(row["ema_s"])
    xp = cross_price(ef, es, cfg)
    xp_pct = xp / close - 1
    if bool(row["cross_up"]):
        signal = "buy" if bool(row["buy_sig"]) else "buy_weak"
    elif bool(row["cross_dn"]):
        signal = "sell"
    elif ef < es:
        signal = "near" if xp_pct <= cfg.near_cross_pct else "none"
    else:
        signal = "warn" if xp_pct >= -cfg.near_cross_pct else "hold"

    # ---- backtest ----
    trades, open_pos = backtest(d, cfg)
    stats = {cap: summarize(trades[cap]) for cap in cfg.stop_caps}
    trades_f, _ = backtest(d, cfg, entry_col="buy_f")   # เฉพาะสัญญาณที่ผ่านเงื่อนไขคำตัดสิน "ซื้อ"
    own_best = pick_best_cap(stats, cfg)

    # ---- ระดับราคาสำหรับวันพรุ่งนี้ (อ้างอิงราคาปิดวันนี้) ----
    support, support_kind = find_support(d, t, close, cfg)
    stops = stop_levels(support, close, cfg)
    resistance = find_resistance(d, t, close, cfg)

    val20 = float(d["value"].iloc[-20:].mean())
    summary = {
            "date": d.index[t].strftime("%Y-%m-%d"),
            "close": round(close, 2),
            "chg": float(close / prev["Close"] - 1),
            "trend": trend,
            "score": score,
            "signal": signal,
            "xp": round(xp, 3),
            "xp_tick": tick_up(xp) if ef < es else tick_down(xp),
            "xp_pct": float(xp_pct),
            "rsi": round(float(row["rsi"]), 1),
            "vol_ratio": round(float(row["vol_ratio"]), 2),
            "atr_pct": float(row["atr"] / close),
            "val20": val20,
            "support": round(support, 2) if support is not None else None,
            "support_kind": support_kind,
            "stops": {cap_key(cap): {"stop": v["stop"], "pct": v["pct"], "clamped": v["clamped"]}
                      for cap, v in stops.items()},
            "resistance": round(resistance, 2) if resistance else None,
            "bt": {cap_key(cap): stats[cap] for cap in cfg.stop_caps},
            "bt_f": {cap_key(cap): summarize(trades_f[cap]) for cap in cfg.stop_caps},
            "best_cap_own": own_best is not None,
            "open_trades": {cap_key(cap): {"entry": p["entry"], "stop": p["stop"],
                                           "date": d.index[p["entry_i"]].strftime("%Y-%m-%d")}
                            for cap, p in open_pos.items()},
            "bars": n,
            "score_items": score_items,
    }
    finalize(summary, own_best if own_best is not None else (market_best_cap or cfg.stop_caps[0]), cfg)
    decide(summary, cfg)
    return {"d": d, "trades": trades, "trades_f": trades_f, "summary": summary}


VERDICT_TH = {
    "buy": "ซื้อ",
    "wait": "รอซื้อ",
    "hold": "ถือต่อ",
    "prep_sell": "เตรียมขาย",
    "sell": "ขาย",
    "avoid": "ยังไม่ซื้อ",
}


def decide(s: dict, cfg: Config = CFG) -> dict:
    """รวมสัญญาณ EMA + แนวโน้มใหญ่ + คะแนน ให้เหลือคำตัดสินคำเดียว พร้อมเหตุผล"""
    sig, trend, score, xp = s["signal"], s["trend"], s["score"], s["xp_tick"]
    trend_ok = trend in ("up", "recovering")
    score_ok = score >= cfg.verdict_min_score
    s["checks"] = [
        {"label": f"EMA{cfg.ema_fast} ตัดขึ้น EMA{cfg.ema_slow} พร้อมวอลุ่มยืนยัน", "ok": sig == "buy"},
        {"label": "แนวโน้มใหญ่เป็นขาขึ้นหรือเริ่มฟื้นตัว", "ok": trend_ok},
        {"label": f"คะแนนแนวโน้มอย่างน้อย {cfg.verdict_min_score}", "ok": score_ok},
    ]
    if sig == "buy" and trend_ok and score_ok:
        v, why = "buy", "ผ่านครบ 3 ข้อ ตามกฎคือซื้อใกล้ราคาเปิดพรุ่งนี้"
    elif sig == "near" and trend_ok and score_ok:
        v, why = "wait", f"แนวโน้มดีแล้ว รอให้ปิดเกิน {xp:.2f} พร้อมวอลุ่ม EMA จึงจะตัดขึ้น"
    elif sig == "buy_weak" and trend_ok and score_ok:
        v, why = "wait", "EMA ตัดขึ้นแล้วแต่วอลุ่มยังน้อย รอวอลุ่มยืนยันอีกวัน"
    elif sig == "sell":
        v, why = "sell", "EMA ตัดลงวันนี้ ถ้าถืออยู่ขายที่ราคาเปิดพรุ่งนี้"
    elif sig in ("hold", "warn") and trend == "down":
        v, why = "sell", "แนวโน้มใหญ่กลับเป็นขาลงแล้ว ถ้าถืออยู่ควรขาย"
    elif sig == "warn":
        v, why = "prep_sell", f"ถ้าปิดต่ำกว่า {xp:.2f} EMA จะตัดลง เตรียมขายถ้าถืออยู่"
    elif sig == "hold":
        v, why = "hold", "EMA ยังขึ้น ถ้าถืออยู่ถือต่อได้ แต่ไม่ควรไล่ซื้อ เพราะไม่ใช่จุดเข้า"
    elif sig in ("buy", "buy_weak", "near"):
        miss = [c["label"] for c in s["checks"][1:] if not c["ok"]]
        v, why = "avoid", "มีสัญญาณ EMA แต่ไม่ผ่าน: " + " และ ".join(miss)
    else:
        v, why = "avoid", "ยังไม่มีสัญญาณซื้อ"
    s["verdict"], s["verdict_why"] = v, why
    return s


def cap_key(cap: float) -> str:
    return str(int(round(cap * 100)))


def finalize(s: dict, cap: float, cfg: Config = CFG) -> dict:
    """ใส่จุดคัท/เป้าขายตามเพดานที่เลือก (เรียกซ้ำได้เมื่อรู้เพดานที่ดีที่สุดของทั้งตลาดแล้ว)"""
    k = cap_key(cap)
    close = s["close"]
    stop = s["stops"][k]["stop"]
    risk = close - stop
    target = tick_up(close + cfg.rr_target * risk) if risk > 0 else None
    s["best_cap"] = int(k)
    s["stop"] = stop
    s["stop_pct"] = stop / close - 1
    s["target"] = target
    s["target_pct"] = (target / close - 1) if target else None
    s["open_trade"] = s["open_trades"].get(k)
    return s
