import json
import os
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

VN_TZ = timezone(timedelta(hours=7))

app = FastAPI(title="AUTOBOT PRIME AI Webhook", version="1.0.0")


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
    mtf_15m: Optional[int] = None   # 1=up, -1=down, 0=sideway
    mtf_60m: Optional[int] = None
    ai_pine_pct: Optional[float] = None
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


def score_signal(sig: dict, now_vn: datetime) -> tuple[float, str, list[str]]:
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

    score = max(5.0, min(95.0, round(score, 1)))
    return score, "HEURISTIC", reasons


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

    score, engine, reasons = score_signal(sig, now_vn)
    if score >= MIN_ENTER_PCT:
        decision = "VÀO LỆNH"
        badge = "🟢"
    elif score >= MIN_WATCH_PCT:
        decision = "CÂN NHẮC"
        badge = "🟡"
    else:
        decision = "BỎ QUA"
        badge = "🔴"

    note = gemini_comment(sig, score, decision, reasons)
    sig.update({"score": score, "engine": engine, "decision": decision, "reasons": reasons})
    _append_jsonl(SIGNALS_FILE, sig)

    lines = [
        f"{badge} <b>{decision} ({score:.1f}%) — {sig['event']} {sig['symbol']} M{sig['timeframe']}</b>",
        f"Entry: <code>{sig['entry']}</code> | SL: <code>{sig.get('sl')}</code>",
        f"TP1: <code>{sig.get('tp1')}</code> | TP2: <code>{sig.get('tp2')}</code> | TP3: <code>{sig.get('tp3')}</code>",
        f"Giờ VN: {sig['ts_vn']} | Engine: {engine} | ID: <code>{sig['signal_id']}</code>",
        "",
        "<b>Lý do:</b>",
        *[f"• {r}" for r in reasons],
    ]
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
