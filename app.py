import json
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).parent / ".env")

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
SIGNALS_FILE = DATA_DIR / "signals.jsonl"
OUTCOMES_FILE = DATA_DIR / "outcomes.jsonl"

WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "").strip()
MIN_ENTER_PCT = float(os.getenv("MIN_ENTER_PCT", "74"))
MIN_WATCH_PCT = float(os.getenv("MIN_WATCH_PCT", "68"))
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
AI_API_KEY = os.getenv("AI_API_KEY", "").strip()
AI_BASE_URL = os.getenv("AI_BASE_URL", "https://api.vilao.ai/v1").strip().rstrip("/")
AI_MODEL = os.getenv("AI_MODEL", "vgpt/gpt-5.6-terra").strip()

VN_TZ = timezone(timedelta(hours=7))

app = FastAPI(title="AUTOBOT PRIME AI Webhook", version="1.1.0")


class SignalPayload(BaseModel):
    secret: Optional[str] = None
    event: str = Field(..., description="BUY | SELL | REV")
    symbol: str = "XAUUSD"
    timeframe: str = "2"
    entry: float
    sl: Optional[float] = None
    tp1: Optional[float] = None
    tp2: Optional[float] = None
    tp3: Optional[float] = None
    adx: Optional[float] = None
    di_p: Optional[float] = None
    di_m: Optional[float] = None
    rsi: Optional[float] = None
    atr: Optional[float] = None
    vol_ratio: Optional[float] = None
    mtf_15m: Optional[int] = None
    mtf_60m: Optional[int] = None
    ai_pine_pct: Optional[float] = None
    real_close: Optional[float] = None
    body_ratio: Optional[float] = None
    upper_wick_ratio: Optional[float] = None
    lower_wick_ratio: Optional[float] = None
    atr_ratio: Optional[float] = None
    ema_dist_atr: Optional[float] = None
    dist_res_atr: Optional[float] = None
    dist_sup_atr: Optional[float] = None
    ema_slope: Optional[int] = None
    signal_id: Optional[str] = None


class OutcomePayload(BaseModel):
    secret: Optional[str] = None
    signal_id: str
    hit_tp1: bool


def _check_secret(secret: Optional[str]) -> None:
    if WEBHOOK_SECRET and secret != WEBHOOK_SECRET:
        raise HTTPException(status_code=401, detail="Invalid webhook secret")


def _append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _extract_features(sig: dict, hour_vn: float) -> list[float]:
    side = 1.0 if sig.get("event") == "BUY" else -1.0
    di_diff = ((sig.get("di_p") or 0.0) - (sig.get("di_m") or 0.0)) * side
    mtf15 = (sig.get("mtf_15m") or 0) * side
    mtf60 = (sig.get("mtf_60m") or 0) * side
    is_bad_session = 1.0 if 13.5 <= hour_vn < 16.0 else 0.0
    is_good_session = 1.0 if (hour_vn >= 20.0 or (2.0 <= hour_vn < 5.0)) else 0.0
    return [
        float(sig.get("adx") or 20.0),
        float(di_diff),
        float(sig.get("rsi") or 50.0),
        float(sig.get("atr") or 3.0),
        float(sig.get("vol_ratio") or 1.0),
        float(mtf15),
        float(mtf60),
        float(sig.get("ai_pine_pct") or 72.0),
        is_bad_session,
        is_good_session,
    ]


def _try_ml_score(sig: dict, hour_vn: float) -> Optional[float]:
    outcomes = {o["signal_id"]: 1 if o["hit_tp1"] else 0 for o in _load_jsonl(OUTCOMES_FILE)}
    if len(outcomes) < 40:
        return None
    signals = _load_jsonl(SIGNALS_FILE)
    X, y = [], []
    for s in signals:
        sid = s.get("signal_id")
        if sid in outcomes:
            X.append(_extract_features(s, s.get("hour_vn", 12.0)))
            y.append(outcomes[sid])
    if len(set(y)) < 2 or len(y) < 40:
        return None
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        model.fit(X, y)
        prob = model.predict_proba([_extract_features(sig, hour_vn)])[0][1]
        return round(float(prob * 100.0), 1)
    except Exception:
        return None


_NEWS_CACHE: dict = {"ts": 0.0, "events": []}
NEWS_WINDOW_MIN = 45
NEWS_CACHE_TTL_SEC = 900


def check_usd_high_impact_news(now_utc: datetime) -> dict:
    now_ts = time.time()
    events = _NEWS_CACHE["events"]
    if now_ts - _NEWS_CACHE["ts"] > NEWS_CACHE_TTL_SEC:
        try:
            resp = requests.get(
                "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=6,
            )
            if resp.ok:
                raw = resp.json()
                parsed_events = []
                for ev in raw:
                    if str(ev.get("country", "")).upper() != "USD":
                        continue
                    if str(ev.get("impact", "")).lower() != "high":
                        continue
                    date_str = ev.get("date")
                    if not date_str:
                        continue
                    try:
                        ev_dt = datetime.fromisoformat(str(date_str).replace("Z", "+00:00")).astimezone(timezone.utc)
                        parsed_events.append({"title": str(ev.get("title", "USD High News")), "dt": ev_dt})
                    except Exception:
                        continue
                events = parsed_events
                _NEWS_CACHE["events"] = events
                _NEWS_CACHE["ts"] = now_ts
        except Exception as exc:
            print(f"[NEWS CHECK WARN] {exc}")
            _NEWS_CACHE["ts"] = now_ts

    nearest = None
    nearest_abs = 10**9
    for ev in events:
        diff_min = (ev["dt"] - now_utc).total_seconds() / 60.0
        if abs(diff_min) < nearest_abs:
            nearest_abs = abs(diff_min)
            nearest = {"title": ev["title"], "minutes_away": round(diff_min)}

    if nearest and abs(nearest["minutes_away"]) <= NEWS_WINDOW_MIN:
        return {"in_window": True, "title": nearest["title"], "minutes_away": nearest["minutes_away"]}
    return {"in_window": False, "title": nearest["title"] if nearest else None, "minutes_away": nearest["minutes_away"] if nearest else None}


def score_signal(sig: dict, now_vn: datetime, news_info: Optional[dict] = None) -> tuple[float, str, list[str]]:
    hour_vn = now_vn.hour + now_vn.minute / 60.0
    reasons: list[str] = []

    ml_pct = _try_ml_score(sig, hour_vn)
    if ml_pct is not None:
        reasons.append(f"Chấm bằng mô hình ML tự học từ lịch sử ({ml_pct:.1f}%)")
        return ml_pct, "ML", reasons

    score = float(sig.get("ai_pine_pct") or 72.0)
    if sig.get("ai_pine_pct") is not None:
        reasons.append(f"AI nội bộ Pine: {sig['ai_pine_pct']:.1f}%")
    else:
        reasons.append("Mức nền: 72.0% (chưa có đủ 40 lệnh ML)")

    if 13.5 <= hour_vn < 16.0:
        score -= 6.0
        reasons.append("Khung 13:30–16:00 VN (lịch sử SL cao 35%) -6%")
    elif hour_vn >= 20.0 or (2.0 <= hour_vn < 5.0):
        score += 2.5
        reasons.append("Khung thanh khoản tốt (20:00–00:00 / 02:00–05:00 VN) +2.5%")

    adx = sig.get("adx")
    if adx is not None:
        if adx >= 25:
            score += 3.0
            reasons.append(f"ADX mạnh ({adx:.1f} >= 25) +3%")
        elif adx < 18:
            score -= 4.0
            reasons.append(f"ADX yếu ({adx:.1f} < 18) -4%")

    side = 1 if sig.get("event") == "BUY" else -1
    if sig.get("mtf_15m") is not None:
        if sig["mtf_15m"] == side:
            score += 2.5
            reasons.append("Thuận xu hướng M15 +2.5%")
        elif sig["mtf_15m"] == -side:
            score -= 8.0
            reasons.append("Ngược xu hướng M15 -8%")

    if sig.get("mtf_60m") is not None:
        if sig["mtf_60m"] == side:
            score += 1.5
            reasons.append("Thuận xu hướng H1 +1.5%")
        elif sig["mtf_60m"] == -side:
            score -= 4.0
            reasons.append("Ngược xu hướng H1 -4%")

    vr = sig.get("vol_ratio")
    if vr is not None:
        if vr >= 1.2:
            score += 2.0
            reasons.append(f"Volume tốt ({vr:.2f}x) +2%")
        elif vr < 0.8:
            score -= 2.5
            reasons.append(f"Volume yếu ({vr:.2f}x) -2.5%")

    if sig.get("event") == "BUY":
        uw = sig.get("upper_wick_ratio")
        if uw is not None and uw >= 0.45:
            score -= 4.0
            reasons.append(f"Nến thật rút râu trên mạnh ({uw*100:.0f}%) -4%")
        dr = sig.get("dist_res_atr")
        if dr is not None and dr <= 0.35:
            score -= 3.5
            reasons.append(f"MUA sát đỉnh gần nhất ({dr:.2f} ATR) -3.5%")
        ed = sig.get("ema_dist_atr")
        if ed is not None and ed >= 2.8:
            score -= 3.0
            reasons.append(f"Giá thật giãn xa EMA chậm (+{ed:.1f} ATR) -3%")
        if sig.get("ema_slope") == 1:
            score += 1.5
            reasons.append("EMA chậm dốc lên +1.5%")
    elif sig.get("event") == "SELL":
        lw = sig.get("lower_wick_ratio")
        if lw is not None and lw >= 0.45:
            score -= 4.0
            reasons.append(f"Nến thật rút râu dưới mạnh ({lw*100:.0f}%) -4%")
        ds = sig.get("dist_sup_atr")
        if ds is not None and ds <= 0.35:
            score -= 3.5
            reasons.append(f"BÁN sát đáy gần nhất ({ds:.2f} ATR) -3.5%")
        ed = sig.get("ema_dist_atr")
        if ed is not None and ed <= -2.8:
            score -= 3.0
            reasons.append(f"Giá thật giãn xa dưới EMA chậm ({ed:.1f} ATR) -3%")
        if sig.get("ema_slope") == -1:
            score += 1.5
            reasons.append("EMA chậm dốc xuống +1.5%")

    ar = sig.get("atr_ratio")
    if ar is not None:
        if ar < 0.65:
            score -= 3.0
            reasons.append(f"Biến động quá yếu (ATR {ar:.2f}x TB) -3%")
        elif ar > 2.2:
            score -= 3.5
            reasons.append(f"Biến động giật mạnh (ATR {ar:.2f}x TB) -3.5%")

    if news_info and news_info.get("in_window"):
        mins = news_info["minutes_away"]
        when_txt = f"sau {mins} phút" if mins >= 0 else f"đã ra {abs(mins)} phút trước"
        score -= 10.0
        reasons.append(f"Tin đỏ USD: {news_info['title']} ({when_txt}) -10%")

    score = max(5.0, min(95.0, round(score, 1)))
    return score, "HEURISTIC", reasons


SYSTEM_PROMPT_TA = (
    "Bạn là chuyên gia phân tích kỹ thuật XAUUSD (scalping M2/M3, tín hiệu trên Heikin Ashi) cho hệ thống AUTOBOT PRIME. "
    "Nhiệm vụ duy nhất: ước tính xác suất chạm TP1 trước khi chạm SL (win_pct từ 5 đến 95) "
    "dựa trên dữ liệu tín hiệu TradingView.\n"
    "Bối cảnh thực tế từ backtest AUTOBOT PRIME:\n"
    "- Mức nền TP1: khoảng 72%–75% khi thuận xu hướng M15/H1.\n"
    "- Khung 13:30–16:00 VN từng có tỷ lệ SL cao (~35%), nên thận trọng hơn.\n"
    "- Khung 20:00–00:00 VN và 02:00–05:00 VN có thanh khoản & tỷ lệ thắng tốt hơn.\n"
    "- ADX >= 25 và +DI/-DI cùng hướng lệnh giúp tăng xác suất; ADX < 18 là vùng đi ngang nhiễu.\n"
    "- Ngược xu hướng M15 hoặc H1 làm giảm mạnh xác suất thắng.\n"
    "- vol_ratio >= 1.2 ủng hộ breakout thật; vol_ratio < 0.8 dễ fakeout.\n"
    "- Dữ liệu NẾN THẬT (bổ sung để khắc phục độ trễ Heikin Ashi):\n"
    "  * BUY mà upper_wick_ratio >= 0.45 hoặc dist_res_atr <= 0.35 → rủi ro fakeout/chạm cản cao.\n"
    "  * SELL mà lower_wick_ratio >= 0.45 hoặc dist_sup_atr <= 0.35 → rủi ro bật đáy cao.\n"
    "  * |ema_dist_atr| >= 2.8 → giá đã chạy xa trung bình, dễ bị kéo ngược.\n"
    "  * atr_ratio < 0.65 (thị trường chết) hoặc > 2.2 (giật bão) → hạ điểm.\n"
    "- TIN ĐỎ USD: nếu usd_high_news.in_window = true (trong ±45 phút có CPI/NFP/FOMC/PPI...) → giảm mạnh win_pct và ưu tiên BỎ QUA/CÂN NHẮC.\n"
    "- Không thổi phồng % thắng (tránh cho 90–95% nếu thiếu đồng thuận đa khung).\n"
    "BẮT BUỘC trả về đúng JSON (không markdown, không giải thích thừa):\n"
    '{"win_pct": 76.5, "decision": "VÀO LỆNH", "reason": "1 câu ngắn tiếng Việt nêu lý do chính"}'
)


def openai_compat_score(sig: dict, base_score: float, now_vn: datetime, news_info: Optional[dict] = None) -> Optional[tuple[float, str, str]]:
    if not (AI_API_KEY and AI_BASE_URL and AI_MODEL):
        return None
    user_content = json.dumps(
        {
            "event": sig.get("event"),
            "symbol": sig.get("symbol"),
            "timeframe_min": sig.get("timeframe"),
            "time_vn": now_vn.strftime("%Y-%m-%d %H:%M"),
            "entry": sig.get("entry"),
            "real_close": sig.get("real_close"),
            "sl": sig.get("sl"),
            "tp1": sig.get("tp1"),
            "tp2": sig.get("tp2"),
            "tp3": sig.get("tp3"),
            "adx": sig.get("adx"),
            "di_p": sig.get("di_p"),
            "di_m": sig.get("di_m"),
            "rsi": sig.get("rsi"),
            "atr": sig.get("atr"),
            "atr_ratio": sig.get("atr_ratio"),
            "vol_ratio": sig.get("vol_ratio"),
            "body_ratio": sig.get("body_ratio"),
            "upper_wick_ratio": sig.get("upper_wick_ratio"),
            "lower_wick_ratio": sig.get("lower_wick_ratio"),
            "ema_dist_atr": sig.get("ema_dist_atr"),
            "dist_res_atr": sig.get("dist_res_atr"),
            "dist_sup_atr": sig.get("dist_sup_atr"),
            "ema_slope": sig.get("ema_slope"),
            "mtf_15m": sig.get("mtf_15m"),
            "mtf_60m": sig.get("mtf_60m"),
            "usd_high_news": news_info,
            "baseline_heuristic_pct": base_score,
        },
        ensure_ascii=False,
    )
    try:
        resp = requests.post(
            f"{AI_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {AI_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": AI_MODEL,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_TA},
                    {"role": "user", "content": user_content},
                ],
            },
            timeout=20,
        )
        if not resp.ok:
            print(f"[AI API ERROR] {resp.status_code}: {resp.text[:200]}")
            return None
        content = resp.json()["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = content.strip("`").replace("json\n", "", 1).strip()
        parsed = json.loads(content)
        win_pct = max(5.0, min(95.0, round(float(parsed["win_pct"]), 1)))
        reason = str(parsed.get("reason", "")).strip()
        decision = str(parsed.get("decision", "")).strip().upper()
        if decision not in ("VÀO LỆNH", "CÂN NHẮC", "BỎ QUA"):
            decision = "VÀO LỆNH" if win_pct >= MIN_ENTER_PCT else ("CÂN NHẮC" if win_pct >= MIN_WATCH_PCT else "BỎ QUA")
        return win_pct, decision, reason
    except Exception as exc:
        print(f"[AI API EXCEPTION] {exc}")
        return None


def gemini_comment(sig: dict, score: float, decision: str, reasons: list[str]) -> str:
    if not GEMINI_API_KEY:
        return ""
    prompt = (
        "Bạn là trợ lý phân tích kỹ thuật XAUUSD ngắn gọn bằng tiếng Việt. "
        f"Tín hiệu: {sig.get('event')} {sig.get('symbol')} khung {sig.get('timeframe')}m, "
        f"entry={sig.get('entry')}, SL={sig.get('sl')}, TP1={sig.get('tp1')}, "
        f"ADX={sig.get('adx')}, RSI={sig.get('rsi')}, điểm AI={score}% ({decision}). "
        f"Yếu tố: {'; '.join(reasons)}. "
        "Viết đúng 2 câu ngắn khuyên nên vào hay bỏ qua và lưu ý rủi ro."
    )
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
        resp = requests.post(
            url,
            params={"key": GEMINI_API_KEY},
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=10,
        )
        if resp.ok:
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        pass
    return ""


def send_telegram(text: str) -> bool:
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        print("\n[TELEGRAM chưa cấu hình — in ra console]\n" + text)
        return False
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"},
            timeout=10,
        )
        return resp.ok
    except Exception as exc:
        print(f"[TELEGRAM ERROR] {exc}")
        return False


@app.get("/health")
def health():
    return {
        "ok": True,
        "signals_logged": len(_load_jsonl(SIGNALS_FILE)),
        "outcomes_logged": len(_load_jsonl(OUTCOMES_FILE)),
    }


@app.post("/webhook")
def webhook(payload: SignalPayload):
    _check_secret(payload.secret)
    now_vn = datetime.now(VN_TZ)
    sig = payload.model_dump()
    sig["signal_id"] = sig.get("signal_id") or now_vn.strftime("%Y%m%d%H%M%S%f")
    sig["ts_vn"] = now_vn.strftime("%Y-%m-%d %H:%M:%S")
    sig["hour_vn"] = round(now_vn.hour + now_vn.minute / 60.0, 2)

    if payload.event.upper() == "REV":
        msg = (
            f"⚠️ <b>DẤU HIỆU ĐẢO CHIỀU ({payload.symbol} {payload.timeframe}m)</b>\n"
            f"Giá: <code>{payload.entry}</code> | Lúc: {sig['ts_vn']} (VN)"
        )
        send_telegram(msg)
        return {"ok": True, "event": "REV", "telegram_sent": bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)}

    now_utc = datetime.now(timezone.utc)
    news_info = check_usd_high_impact_news(now_utc)
    score, engine, reasons = score_signal(sig, now_vn, news_info)
    ai_res = openai_compat_score(sig, score, now_vn, news_info)
    note = ""
    if ai_res is not None:
        ai_pct, ai_decision, ai_reason = ai_res
        reasons.insert(0, f"AI ({AI_MODEL}): {ai_pct:.1f}% — {ai_reason}")
        score = ai_pct
        decision = ai_decision
        engine = f"{engine}+AI"
    else:
        if score >= MIN_ENTER_PCT:
            decision = "VÀO LỆNH"
        elif score >= MIN_WATCH_PCT:
            decision = "CÂN NHẮC"
        else:
            decision = "BỎ QUA"
        note = gemini_comment(sig, score, decision, reasons)

    badge = "🟢" if decision == "VÀO LỆNH" else ("🟡" if decision == "CÂN NHẮC" else "🔴")
    sig.update({"score": score, "engine": engine, "decision": decision, "reasons": reasons, "usd_news": news_info})
    _append_jsonl(SIGNALS_FILE, sig)

    lines = [
        f"{badge} <b>{decision} ({score:.1f}%) — {sig['event']} {sig['symbol']} M{sig['timeframe']}</b>",
        f"Entry: <code>{sig['entry']}</code> | SL: <code>{sig.get('sl')}</code>",
        f"TP1: <code>{sig.get('tp1')}</code> | TP2: <code>{sig.get('tp2')}</code> | TP3: <code>{sig.get('tp3')}</code>",
        f"Giờ VN: {sig['ts_vn']} | Engine: {engine} | ID: <code>{sig['signal_id']}</code>",
    ]
    if news_info and news_info.get("in_window"):
        mins = news_info["minutes_away"]
        when_txt = f"sau {mins}p" if mins >= 0 else f"đã ra {abs(mins)}p trước"
        lines.append(f"⚠️ <b>Tin đỏ USD:</b> {news_info['title']} ({when_txt})")
    lines.extend(["", "<b>Lý do:</b>", *[f"• {r}" for r in reasons]])
    if note:
        lines.extend(["", f"<b>AI nhận định:</b> {note}"])

    sent = send_telegram("\n".join(lines))
    return {"ok": True, "signal_id": sig["signal_id"], "decision": decision, "score": score, "engine": engine, "telegram_sent": sent}


@app.post("/outcome")
def log_outcome(payload: OutcomePayload):
    _check_secret(payload.secret)
    row = payload.model_dump(exclude={"secret"})
    row["ts_vn"] = datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M:%S")
    _append_jsonl(OUTCOMES_FILE, row)
    return {"ok": True, "total_outcomes": len(_load_jsonl(OUTCOMES_FILE))}
