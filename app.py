import hashlib
import hmac
import json
import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).parent / ".env")

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
SIGNALS_FILE = DATA_DIR / "signals.jsonl"
OUTCOMES_FILE = DATA_DIR / "outcomes.jsonl"
KEYS_FILE = DATA_DIR / "keys.json"
USERS_FILE = DATA_DIR / "users.json"

WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "").strip()
ADMIN_KEY = os.getenv("ADMIN_KEY", WEBHOOK_SECRET or "admin-autobot-2026").strip()
ADMIN_USER = os.getenv("ADMIN_USER", "admin").strip().lower()
ADMIN_PASS = os.getenv("ADMIN_PASS", "").strip()
SESSION_SECRET = os.getenv("SESSION_SECRET", ADMIN_KEY).strip()
SESSION_COOKIE = "autobot_session"
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
GOOGLE_REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", "").strip()
_RATE_BUCKETS: dict[str, list[float]] = {}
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

app = FastAPI(title="AUTOBOT PRIME Multi-Agent AI Webhook", version="2.1.0")


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def _check_rate_limit(key: str, max_hits: int = 12, window_sec: int = 300) -> None:
    now = time.time()
    hits = [t for t in _RATE_BUCKETS.get(key, []) if now - t < window_sec]
    if len(hits) >= max_hits:
        raise HTTPException(status_code=429, detail="Thao tác quá nhanh. Vui lòng thử lại sau vài phút.")
    hits.append(now)
    _RATE_BUCKETS[key] = hits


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
    ai_pine_pct: Optional[float] = None  # % từ biến AI nội bộ của AUTOBOT PRIME
    # #1 Cấu trúc giá & nến THẬT (hoạt động cả khi chart đang để Heikin Ashi)
    real_close: Optional[float] = None
    body_ratio: Optional[float] = None        # thân nến / biên độ cả nến (0..1)
    upper_wick_ratio: Optional[float] = None  # râu trên / biên độ cả nến (0..1)
    lower_wick_ratio: Optional[float] = None  # râu dưới / biên độ cả nến (0..1)
    atr_ratio: Optional[float] = None         # ATR / ATR trung bình 50 nến
    ema_dist_atr: Optional[float] = None      # (giá thật - EMA chậm) / ATR
    dist_res_atr: Optional[float] = None      # (đỉnh 20 nến thật - giá thật) / ATR
    dist_sup_atr: Optional[float] = None      # (giá thật - đáy 20 nến thật) / ATR
    ema_slope: Optional[int] = None           # 1=dốc lên, -1=dốc xuống, 0=đi ngang
    signal_id: Optional[str] = None
    sync: Optional[bool] = False              # True cho MT5 chờ kết quả trực tiếp; False cho TradingView trả 200 tức thì


class OutcomePayload(BaseModel):
    secret: Optional[str] = None
    signal_id: str
    hit_tp1: bool  # True = thắng TP1, False = chạm SL


class LoginPayload(BaseModel):
    key: str


class RegisterPayload(BaseModel):
    email: str
    password: str
    name: str = ""
    key: str = ""


class AccountLoginPayload(BaseModel):
    email: str
    password: str


class RedeemKeyPayload(BaseModel):
    key: str


def _load_users() -> dict:
    if not USERS_FILE.exists():
        return {}
    try:
        return json.loads(USERS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_users(data: dict) -> None:
    USERS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100000)
    return f"{salt}${dk.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    if not stored or "$" not in stored:
        return False
    salt, _ = stored.split("$", 1)
    return hmac.compare_digest(_hash_password(password, salt), stored)


def _user_has_active_license(user: dict) -> tuple[bool, Optional[str]]:
    lk = user.get("license_key")
    if lk:
        ok, _, _, exp_iso = _check_license_key(lk)
        if ok:
            return True, exp_iso
    trial_exp = user.get("trial_expires_at")
    if trial_exp:
        try:
            if datetime.now(VN_TZ) <= datetime.fromisoformat(trial_exp):
                return True, trial_exp
        except Exception:
            pass
    return False, user.get("expires_at") or trial_exp


def _get_auth_identity(request: Request) -> tuple[bool, bool, bool, str, Optional[str]]:
    """Trả về (logged_in, has_active_access, is_admin, identity, expires_at_iso)."""
    token = request.cookies.get(SESSION_COOKIE)
    raw = _verify_token(token)
    if not raw:
        return False, False, False, "", None
    if raw.startswith("user:"):
        email = raw[5:]
        users = _load_users()
        u = users.get(email)
        if not u:
            return False, False, False, "", None
        active, exp_iso = _user_has_active_license(u)
        return True, active, bool(u.get("is_admin", False)), email, exp_iso
    ok, is_admin, _, exp_iso = _check_license_key(raw)
    if not ok:
        return False, False, False, "", None
    return True, True, is_admin, raw, exp_iso


class CreateKeyPayload(BaseModel):
    note: str = ""
    days: int = 30  # 0 = vĩnh viễn, 1 = 1 ngày, 7 = 7 ngày, 30 = 1 tháng...
    custom_key: Optional[str] = None


class UpdateKeyPayload(BaseModel):
    key: str
    action: str  # "toggle" | "extend30" | "delete"


def _load_keys() -> dict:
    if not KEYS_FILE.exists():
        return {}
    try:
        return json.loads(KEYS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_keys(data: dict) -> None:
    KEYS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _sign_token(raw_key: str) -> str:
    sig = hmac.new(SESSION_SECRET.encode("utf-8"), raw_key.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
    return f"{raw_key}|{sig}"


def _verify_token(token: Optional[str]) -> Optional[str]:
    if not token or "|" not in token:
        return None
    raw_key, sig = token.rsplit("|", 1)
    expected = hmac.new(SESSION_SECRET.encode("utf-8"), raw_key.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
    if hmac.compare_digest(sig, expected):
        return raw_key
    return None


def _check_license_key(raw_key: str) -> tuple[bool, bool, str, Optional[str]]:
    """Trả về (valid, is_admin, message, expires_at_iso)."""
    k = (raw_key or "").strip()
    if not k:
        return False, False, "Vui lòng nhập key.", None
    if ADMIN_KEY and hmac.compare_digest(k, ADMIN_KEY):
        return True, True, "OK (Admin)", None
    keys = _load_keys()
    info = keys.get(k)
    if not info:
        return False, False, "Key không tồn tại.", None
    if info.get("disabled"):
        return False, False, "Key đã bị khóa.", info.get("expires_at")
    exp_iso = info.get("expires_at")
    if exp_iso:
        try:
            exp_dt = datetime.fromisoformat(exp_iso)
            if datetime.now(VN_TZ) > exp_dt:
                return False, False, "Key đã hết hạn.", exp_iso
        except Exception:
            pass
    return True, False, "OK", exp_iso


def _get_session(request: Request) -> tuple[bool, bool, str, Optional[str]]:
    logged_in, active, is_admin, ident, exp_iso = _get_auth_identity(request)
    if not (logged_in and active):
        return False, False, "", None
    return True, is_admin, ident, exp_iso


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
    """Tự động huấn luyện LogisticRegression khi có >= 40 lệnh đã gắn nhãn TP1/SL."""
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
NEWS_CACHE_TTL_SEC = 900  # 15 phút


def check_usd_high_impact_news(now_utc: datetime) -> dict:
    """Kiểm tra tin đỏ USD trong ±45 phút từ lịch ForexFactory miễn phí (có cache 15 phút)."""
    import time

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
            _NEWS_CACHE["ts"] = now_ts  # tránh gọi lặp khi lỗi mạng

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

    # Điểm cơ sở khi chưa đủ 40 lệnh đã gắn nhãn TP1/SL
    score = float(sig.get("ai_pine_pct") or 72.0)
    if sig.get("ai_pine_pct") is not None:
        reasons.append(f"AI nội bộ Pine: {sig['ai_pine_pct']:.1f}%")
    else:
        reasons.append("Mức nền: 72.0% (chưa có đủ 40 lệnh ML)")

    # Khung giờ VN (dựa trên kết quả test M2 Nến thường)
    if 13.5 <= hour_vn < 16.0:
        score -= 6.0
        reasons.append("Khung 13:30–16:00 VN (lịch sử SL cao 35%) -6%")
    elif hour_vn >= 20.0 or (2.0 <= hour_vn < 5.0):
        score += 2.5
        reasons.append("Khung thanh khoản tốt (20:00–00:00 / 02:00–05:00 VN) +2.5%")

    # Sức mạnh xu hướng ADX & DI
    adx = sig.get("adx")
    if adx is not None:
        if adx >= 25:
            score += 3.0
            reasons.append(f"ADX mạnh ({adx:.1f} >= 25) +3%")
        elif adx < 18:
            score -= 4.0
            reasons.append(f"ADX yếu ({adx:.1f} < 18) -4%")

    # Đồng thuận đa khung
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

    # Khối lượng
    vr = sig.get("vol_ratio")
    if vr is not None:
        if vr >= 1.2:
            score += 2.0
            reasons.append(f"Volume tốt ({vr:.2f}x) +2%")
        elif vr < 0.8:
            score -= 2.5
            reasons.append(f"Volume yếu ({vr:.2f}x) -2.5%")

    # #1 Cấu trúc giá & nến THẬT (bắt fakeout / sát cản / đu xa EMA khi dùng Heikin Ashi)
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

    # #2 Tin đỏ USD
    if news_info and news_info.get("in_window"):
        mins = news_info["minutes_away"]
        when_txt = f"sau {mins} phút" if mins >= 0 else f"đã ra {abs(mins)} phút trước"
        score -= 10.0
        reasons.append(f"Tin đỏ USD: {news_info['title']} ({when_txt}) -10%")

    score = max(5.0, min(95.0, round(score, 1)))
    return score, "HEURISTIC", reasons


PROMPT_BULL = (
    "Bạn là BULL AGENT (phe ủng hộ kèo) cho hệ thống AUTOBOT PRIME đánh XAUUSD khung M3/M6. "
    "Dựa strictly vào dữ liệu JSON được cung cấp, hãy nêu TỐI ĐA 1 câu ngắn tiếng Việt (<= 22 từ) "
    "trình bày luận điểm MẠNH NHẤT ủng hộ lệnh này chạm TP1 trước SL."
)

PROMPT_BEAR = (
    "Bạn là BEAR AGENT (phe phản biện/bắt lỗi) cho hệ thống AUTOBOT PRIME đánh XAUUSD khung M3/M6 "
    "(tín hiệu trên Heikin Ashi nên cần soi kỹ nến thật). "
    "Dựa strictly vào dữ liệu JSON được cung cấp, hãy nêu TỐI ĐA 1 câu ngắn tiếng Việt (<= 22 từ) "
    "chỉ ra RỦI RO LỚN NHẤT khiến lệnh này dính SL hoặc fakeout (râu nến thật, sát cản, giãn EMA, ATR, volume, giờ xấu, tin đỏ USD)."
)

def evaluate_hard_vetoes(sig: dict, news_info: Optional[dict] = None) -> list[str]:
    """LUẬT THÉP (chặn cứng bằng code, AI Agent KHÔNG được phép ghi đè)."""
    vetoes: list[str] = []
    ev = str(sig.get("event", "")).upper()
    side = 1 if ev == "BUY" else (-1 if ev == "SELL" else 0)

    # 1. Cấm đánh tin đỏ USD trong ±45 phút
    if news_info and news_info.get("in_window"):
        mins = news_info.get("minutes_away", 0)
        when_txt = f"sau {mins}p" if mins >= 0 else f"đã ra {abs(mins)}p trước"
        vetoes.append(f"LUẬT 1 — Tin đỏ USD: {news_info.get('title')} ({when_txt})")

    # 2. Cấm đánh ngược xu hướng M15
    if side != 0 and sig.get("mtf_15m") is not None and sig.get("mtf_15m") == -side:
        vetoes.append("LUẬT 2 — Ngược xu hướng khung lớn M15")

    # 3. Cấm vào khi mất xu hướng (ADX quá yếu)
    adx = sig.get("adx")
    if adx is not None and adx < 20.0:
        vetoes.append(f"LUẬT 3 — ADX quá yếu ({adx:.1f} < 20)")

    # 4. Cấm đuổi khi nến thật rút râu ngược chiều >= 50%
    if ev == "BUY":
        uw = sig.get("upper_wick_ratio")
        if uw is not None and uw >= 0.50:
            vetoes.append(f"LUẬT 4 — Nến thật rút râu trên mạnh ({uw*100:.0f}% >= 50%)")
    elif ev == "SELL":
        lw = sig.get("lower_wick_ratio")
        if lw is not None and lw >= 0.50:
            vetoes.append(f"LUẬT 4 — Nến thật rút râu dưới mạnh ({lw*100:.0f}% >= 50%)")

    # 5. Cấm mua đỉnh / bán đáy khi giá thật giãn quá xa EMA chậm
    ed = sig.get("ema_dist_atr")
    if ed is not None:
        if ev == "BUY" and ed >= 3.2:
            vetoes.append(f"LUẬT 5 — Giá giãn quá xa trên EMA chậm (+{ed:.2f} ATR >= 3.2)")
        elif ev == "SELL" and ed <= -3.2:
            vetoes.append(f"LUẬT 5 — Giá giãn quá xa dưới EMA chậm ({ed:.2f} ATR <= -3.2)")

    # 6. Cấm đánh khi biến động bất thường (chợ chết hoặc giật bão)
    ar = sig.get("atr_ratio")
    if ar is not None:
        if ar < 0.55:
            vetoes.append(f"LUẬT 6 — Thị trường quá lặng (ATR {ar:.2f}x < 0.55)")
        elif ar > 2.50:
            vetoes.append(f"LUẬT 6 — Biến động giật bão bất thường (ATR {ar:.2f}x > 2.50)")

    # 7. Cấm đánh khi thanh khoản/volume quá cạn
    vr = sig.get("vol_ratio")
    if vr is not None and vr < 0.65:
        vetoes.append(f"LUẬT 7 — Volume quá cạn ({vr:.2f}x < 0.65)")

    return vetoes


PROMPT_JUDGE = (
    "Bạn là RISK JUDGE (Trọng tài quản trị rủi ro) của hệ thống multi-agent kiểu TradingAgents "
    "cho AUTOBOT PRIME đánh XAUUSD khung M3/M6 (tín hiệu trên Heikin Ashi).\n"
    "LUẬT THÉP TỐI THƯỢNG: BẢO TOÀN VỐN LÀ SỐ 1. Bỏ lỡ kèo không mất tiền — duyệt kèo ẩu làm người dùng mất tiền thật.\n"
    "Nhiệm vụ: đọc kỹ dữ liệu định lượng + lập luận BULL AGENT + phản biện BEAR AGENT + tin đỏ USD, "
    "sau đó ước tính xác suất chạm TP1 trước SL (win_pct từ 5 đến 95) một cách NGHIÊM KHẮC, KHÁCH QUAN.\n"
    "Quy chuẩn kỷ luật:\n"
    "- Mức nền TP1: 72%–75% CHỈ KHI thuận M15/H1 và cấu trúc nến thật sạch.\n"
    "- Khung 13:30–16:00 VN từng có tỷ lệ SL cao (~35%); 20:00–00:00 & 02:00–05:00 VN ổn hơn.\n"
    "- Phạt nặng nếu: ngược H1, râu nến thật ngược chiều >= 0.40, sát đỉnh/đáy <= 0.35 ATR, |ema_dist_atr| >= 2.8, atr_ratio < 0.65 hoặc > 2.2, vol_ratio < 0.8.\n"
    "- Nếu Bear Agent chỉ ra rủi ro cấu trúc rõ ràng mà Bull Agent không bác bỏ được bằng số liệu -> BẮT BUỘC hạ win_pct < 74%.\n"
    "- Cấm thổi phồng % thắng (tối đa hiếm khi vượt 82% nếu còn bất kỳ cảnh báo nào).\n"
    "BẮT BUỘC trả về đúng JSON (không markdown, không giải thích thừa):\n"
    '{"win_pct": 74.5, "decision": "VÀO LỆNH", "reason": "1 câu kết luận ngắn tiếng Việt cân bằng cả Bull và Bear"}'
)


def _call_llm(system_prompt: str, user_content: str, timeout: int = 18) -> Optional[str]:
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
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
            },
            timeout=timeout,
        )
        if not resp.ok:
            print(f"[AI API ERROR] {resp.status_code}: {resp.text[:200]}")
            return None
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        print(f"[AI API EXCEPTION] {exc}")
        return None


def multi_agent_score(sig: dict, base_score: float, now_vn: datetime, news_info: Optional[dict] = None) -> Optional[dict]:
    """Chạy Bull vs Bear song song rồi qua Risk Judge (kiến trúc rút gọn kiểu TradingAgents)."""
    if not (AI_API_KEY and AI_BASE_URL and AI_MODEL):
        return None

    payload_dict = {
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
    }
    market_json = json.dumps(payload_dict, ensure_ascii=False)

    # Bước 1: Bull & Bear tranh luận song song
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_bull = pool.submit(_call_llm, PROMPT_BULL, market_json, 15)
        f_bear = pool.submit(_call_llm, PROMPT_BEAR, market_json, 15)
        bull_arg = f_bull.result() or "Không có dữ liệu phản hồi từ Bull Agent."
        bear_arg = f_bear.result() or "Không có dữ liệu phản hồi từ Bear Agent."

    # Bước 2: Risk Judge tổng hợp & chốt điểm khách quan
    judge_input = json.dumps(
        {
            "market_data": payload_dict,
            "bull_case": bull_arg,
            "bear_case": bear_arg,
        },
        ensure_ascii=False,
    )
    content = _call_llm(PROMPT_JUDGE, judge_input, 20)
    if not content:
        return None
    try:
        if content.startswith("```"):
            content = content.strip("`").replace("json\n", "", 1).strip()
        parsed = json.loads(content)
        raw_win_pct = max(5.0, min(95.0, round(float(parsed["win_pct"]), 1)))
        # LUẬT 8: Khóa trần chống AI ảo giác/tự nâng điểm quá +4% so với điểm định lượng gốc
        max_allowed = min(95.0, round(base_score + 4.0, 1))
        win_pct = min(raw_win_pct, max_allowed)
        reason = str(parsed.get("reason", "")).strip()
        if raw_win_pct > max_allowed:
            reason = f"{reason} [Khóa trần chống thổi điểm: {raw_win_pct:.1f}%→{win_pct:.1f}%]".strip()
        decision = "VÀO LỆNH" if win_pct >= MIN_ENTER_PCT else ("CÂN NHẮC" if win_pct >= MIN_WATCH_PCT else "BỎ QUA")
        return {
            "win_pct": win_pct,
            "decision": decision,
            "reason": reason,
            "bull": bull_arg,
            "bear": bear_arg,
        }
    except Exception as exc:
        print(f"[JUDGE PARSE ERROR] {exc} | raw={content[:200]}")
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


def _process_and_send_signal(sig: dict, now_vn: datetime) -> dict:
    if str(sig.get("event", "")).upper() == "REV":
        msg = (
            f"⚠️ <b>DẤU HIỆU ĐẢO CHIỀU ({sig.get('symbol')} {sig.get('timeframe')}m)</b>\n"
            f"Giá: <code>{sig.get('entry')}</code> | Lúc: {sig['ts_vn']} (VN)"
        )
        sent = send_telegram(msg)
        return {"ok": True, "event": "REV", "telegram_sent": sent}

    now_utc = datetime.now(timezone.utc)
    news_info = check_usd_high_impact_news(now_utc)
    score, engine, reasons = score_signal(sig, now_vn, news_info)
    vetoes = evaluate_hard_vetoes(sig, news_info)

    note = ""
    bull_txt = ""
    bear_txt = ""
    judge_txt = ""
    ma_res = None

    if vetoes:
        # Chặn cứng bằng LUẬT THÉP: không cho AI Agent ghi đè kèo nguy hiểm
        score = min(score, 55.0)
        decision = "BỎ QUA"
        engine = f"{engine}+VETO"
        judge_txt = "CHẶN CỨNG BỞI LUẬT THÉP — KHÔNG VÀO LỆNH."
        reasons = [f"🛡️ {v}" for v in vetoes] + reasons
    else:
        ma_res = multi_agent_score(sig, score, now_vn, news_info)
        if ma_res is not None:
            score = ma_res["win_pct"]
            decision = ma_res["decision"]
            bull_txt = ma_res["bull"]
            bear_txt = ma_res["bear"]
            judge_txt = ma_res["reason"]
            engine = f"{engine}+AGENTS"
        else:
            # FAIL-CLOSED: Khi 3-Agent AI lỗi/timeout, không tự động duyệt "VÀO LỆNH"
            if score >= MIN_WATCH_PCT:
                decision = "CÂN NHẮC"
                reasons.append("🛡️ LUẬT 8 (Fail-Closed) — 3-Agent AI lỗi/timeout, hạ về CÂN NHẮC")
            else:
                decision = "BỎ QUA"
            note = gemini_comment(sig, score, decision, reasons)

    badge = "🟢" if decision == "VÀO LỆNH" else ("🟡" if decision == "CÂN NHẮC" else "🔴")
    sig.update({
        "score": score,
        "engine": engine,
        "decision": decision,
        "reasons": reasons,
        "usd_news": news_info,
        "bull": bull_txt,
        "bear": bear_txt,
        "judge": judge_txt,
    })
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
    if ma_res is not None:
        lines.extend([
            "",
            f"🟢 <b>Bull:</b> {bull_txt}",
            f"🔴 <b>Bear:</b> {bear_txt}",
            f"⚖️ <b>Trọng tài:</b> {judge_txt}",
        ])
    lines.extend(["", "<b>Chỉ số & Lý do:</b>", *[f"• {r}" for r in reasons]])
    if note:
        lines.extend(["", f"<b>AI nhận định:</b> {note}"])

    sent = send_telegram("\n".join(lines))
    return {"ok": True, "signal_id": sig["signal_id"], "decision": decision, "score": score, "engine": engine, "telegram_sent": sent}


@app.post("/webhook")
async def webhook(request: Request, background_tasks: BackgroundTasks):
    raw_bytes = await request.body()
    raw_text = raw_bytes.decode("utf-8", errors="ignore").strip()
    try:
        data = json.loads(raw_text)
    except Exception:
        # TradingView có thể gửi kèm 1 dòng chữ thường trùng lặp (vd: "BÁN tại ...") -> bỏ qua êm để không báo lỗi 422
        return {"ok": True, "ignored": "non_json_alert"}
    if not isinstance(data, dict):
        return {"ok": True, "ignored": "invalid_json_object"}
    try:
        payload = SignalPayload(**data)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    _check_secret(payload.secret)
    now_vn = datetime.now(VN_TZ)
    sig = payload.model_dump()
    sig["signal_id"] = sig.get("signal_id") or now_vn.strftime("%Y%m%d%H%M%S%f")
    sig["ts_vn"] = now_vn.strftime("%Y-%m-%d %H:%M:%S")
    sig["hour_vn"] = round(now_vn.hour + now_vn.minute / 60.0, 2)

    is_sync = bool(payload.sync) or request.query_params.get("sync") == "1"
    if is_sync:
        return _process_and_send_signal(sig, now_vn)

    # TradingView chỉ chờ ~3 giây -> trả 200 OK ngay lập tức và xử lý 3-Agent AI chạy nền
    background_tasks.add_task(_process_and_send_signal, sig, now_vn)
    return {"ok": True, "queued": True, "signal_id": sig["signal_id"]}


@app.post("/outcome")
def log_outcome(payload: OutcomePayload, request: Request):
    ok_sess, is_admin, _, _ = _get_session(request)
    if not is_admin:
        _check_secret(payload.secret)
    row = payload.model_dump(exclude={"secret"})
    row["ts_vn"] = datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M:%S")
    _append_jsonl(OUTCOMES_FILE, row)
    return {"ok": True, "total_outcomes": len(_load_jsonl(OUTCOMES_FILE))}


@app.post("/api/auth/login")
def api_login(payload: LoginPayload, response: Response):
    ok, is_admin, msg, exp_iso = _check_license_key(payload.key)
    if not ok:
        raise HTTPException(status_code=401, detail=msg)
    token = _sign_token(payload.key.strip())
    response.set_cookie(
        key=SESSION_COOKIE,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=30 * 86400,
    )
    return {"ok": True, "is_admin": is_admin, "expires_at": exp_iso}


@app.post("/api/auth/logout")
def api_logout(response: Response):
    response.delete_cookie(SESSION_COOKIE)
    return {"ok": True}


@app.post("/api/auth/register")
def api_register(payload: RegisterPayload, request: Request, response: Response):
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(f"reg:{client_ip}", max_hits=10, window_sec=300)
    email = payload.email.strip().lower()
    if len(email) < 3 or len(payload.password) < 6:
        raise HTTPException(status_code=400, detail="Email/tài khoản tối thiểu 3 ký tự và mật khẩu >= 6 ký tự.")
    if email == ADMIN_USER or email == "admin":
        raise HTTPException(status_code=400, detail="Tên tài khoản này đã được hệ thống giữ.")
    users = _load_users()
    if email in users:
        raise HTTPException(status_code=400, detail="Tài khoản đã tồn tại.")
    now = datetime.now(VN_TZ)
    trial_exp = (now + timedelta(days=7)).isoformat()
    users[email] = {
        "name": payload.name.strip() or email.split("@")[0],
        "password_hash": _hash_password(payload.password),
        "provider": "local",
        "license_key": None,
        "trial_expires_at": trial_exp,
        "is_admin": False,
        "created_at": now.strftime("%Y-%m-%d %H:%M"),
    }
    _save_users(users)
    is_https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    token = _sign_token(f"user:{email}")
    response.set_cookie(key=SESSION_COOKIE, value=token, httponly=True, secure=is_https, samesite="lax", max_age=30 * 86400)
    return {"ok": True, "activated": True, "email": email, "trial_expires_at": trial_exp}


@app.post("/api/auth/login-account")
def api_login_account(payload: AccountLoginPayload, request: Request, response: Response):
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(f"login:{client_ip}", max_hits=15, window_sec=300)
    email = payload.email.strip().lower()
    pw = payload.password
    is_https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    if (
        (email == ADMIN_USER and ADMIN_PASS and hmac.compare_digest(pw, ADMIN_PASS))
        or (email == "admin" and ADMIN_KEY and hmac.compare_digest(pw.strip(), ADMIN_KEY))
    ):
        token = _sign_token(ADMIN_KEY)
        response.set_cookie(key=SESSION_COOKIE, value=token, httponly=True, secure=is_https, samesite="lax", max_age=30 * 86400)
        return {"ok": True, "is_admin": True, "expires_at": None}
    users = _load_users()
    u = users.get(email)
    if not u or u.get("provider") != "local" or not _verify_password(pw, u.get("password_hash", "")):
        raise HTTPException(status_code=401, detail="Sai tài khoản hoặc mật khẩu.")
    active, exp_iso = _user_has_active_license(u)
    token = _sign_token(f"user:{email}")
    response.set_cookie(key=SESSION_COOKIE, value=token, httponly=True, secure=is_https, samesite="lax", max_age=30 * 86400)
    return {"ok": True, "is_admin": bool(u.get("is_admin", False)), "has_access": active, "expires_at": exp_iso}


@app.post("/api/auth/redeem-key")
def api_redeem_key(payload: RedeemKeyPayload, request: Request):
    logged_in, _, is_admin, ident, _ = _get_auth_identity(request)
    if not logged_in:
        raise HTTPException(status_code=401, detail="Vui lòng đăng nhập trước.")
    new_key = payload.key.strip()
    ok, is_adm_key, msg, exp_iso = _check_license_key(new_key)
    if not ok:
        raise HTTPException(status_code=400, detail=f"Key không hợp lệ: {msg}")
    users = _load_users()
    if ident in users:
        users[ident]["license_key"] = new_key
        if is_adm_key:
            users[ident]["is_admin"] = True
        _save_users(users)
    return {"ok": True, "expires_at": exp_iso, "is_admin": is_admin or is_adm_key}


@app.get("/auth/google")
def google_login(request: Request):
    from urllib.parse import urlencode
    if not (GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET):
        raise HTTPException(
            status_code=503,
            detail="Chưa cấu hình GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET trên Render Environment.",
        )
    redirect_uri = GOOGLE_REDIRECT_URI or str(request.url_for("google_callback"))
    params = urlencode({
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "prompt": "select_account",
    })
    from fastapi.responses import RedirectResponse
    return RedirectResponse(f"https://accounts.google.com/o/oauth2/v2/auth?{params}")


@app.get("/auth/google/callback", name="google_callback")
def google_callback(code: str, request: Request):
    from fastapi.responses import RedirectResponse
    if not (GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET):
        return RedirectResponse("/?err=google_not_configured")
    redirect_uri = GOOGLE_REDIRECT_URI or str(request.url_for("google_callback"))
    tok_resp = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "code": code,
            "client_id": GOOGLE_CLIENT_ID,
            "client_secret": GOOGLE_CLIENT_SECRET,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        },
        timeout=10,
    )
    if not tok_resp.ok:
        return RedirectResponse("/?err=google_token_failed")
    access_token = tok_resp.json().get("access_token", "")
    info_resp = requests.get(
        "https://www.googleapis.com/oauth2/v3/userinfo",
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=10,
    )
    if not info_resp.ok:
        return RedirectResponse("/?err=google_userinfo_failed")
    info = info_resp.json()
    email = str(info.get("email", "")).strip().lower()
    if not email:
        return RedirectResponse("/?err=google_no_email")
    users = _load_users()
    if email not in users:
        users[email] = {
            "name": info.get("name", email.split("@")[0]),
            "provider": "google",
            "license_key": None,
            "is_admin": False,
            "created_at": datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M"),
        }
        _save_users(users)
    active, _ = _user_has_active_license(users[email])
    if not active:
        return RedirectResponse("/?err=need_key")
    resp = RedirectResponse("/")
    resp.set_cookie(key=SESSION_COOKIE, value=_sign_token(f"user:{email}"), httponly=True, samesite="lax", max_age=30 * 86400)
    return resp


@app.get("/api/admin/keys")
def api_list_keys(request: Request):
    ok, is_admin, _, _ = _get_session(request)
    if not (ok and is_admin):
        raise HTTPException(status_code=403, detail="Admin only")
    now = datetime.now(VN_TZ)
    items = []
    for k, info in _load_keys().items():
        exp_iso = info.get("expires_at")
        expired = False
        if exp_iso:
            try:
                expired = now > datetime.fromisoformat(exp_iso)
            except Exception:
                pass
        items.append({
            "key": k,
            "note": info.get("note", ""),
            "created_at": info.get("created_at", ""),
            "expires_at": exp_iso,
            "disabled": bool(info.get("disabled", False)),
            "expired": expired,
        })
    items.sort(key=lambda x: x["created_at"], reverse=True)
    return {"ok": True, "keys": items}


@app.post("/api/admin/keys")
def api_create_key(payload: CreateKeyPayload, request: Request):
    ok, is_admin, _, _ = _get_session(request)
    if not (ok and is_admin):
        raise HTTPException(status_code=403, detail="Admin only")
    keys = _load_keys()
    new_key = (payload.custom_key or "").strip() or ("ABP-" + secrets.token_hex(4).upper())
    if new_key in keys or (ADMIN_KEY and new_key == ADMIN_KEY):
        raise HTTPException(status_code=400, detail="Key đã tồn tại")
    now = datetime.now(VN_TZ)
    exp_iso = None if payload.days <= 0 else (now + timedelta(days=payload.days)).isoformat()
    keys[new_key] = {
        "note": payload.note.strip(),
        "created_at": now.strftime("%Y-%m-%d %H:%M"),
        "expires_at": exp_iso,
        "days": payload.days,
        "disabled": False,
    }
    _save_keys(keys)
    return {"ok": True, "key": new_key, "expires_at": exp_iso}


@app.post("/api/admin/keys/update")
def api_update_key(payload: UpdateKeyPayload, request: Request):
    ok, is_admin, _, _ = _get_session(request)
    if not (ok and is_admin):
        raise HTTPException(status_code=403, detail="Admin only")
    keys = _load_keys()
    if payload.key not in keys:
        raise HTTPException(status_code=404, detail="Không tìm thấy key")
    if payload.action == "delete":
        del keys[payload.key]
    elif payload.action == "toggle":
        keys[payload.key]["disabled"] = not bool(keys[payload.key].get("disabled", False))
    elif payload.action == "extend30":
        now = datetime.now(VN_TZ)
        cur_exp = keys[payload.key].get("expires_at")
        base = now
        if cur_exp:
            try:
                parsed = datetime.fromisoformat(cur_exp)
                if parsed > now:
                    base = parsed
            except Exception:
                pass
        keys[payload.key]["expires_at"] = (base + timedelta(days=30)).isoformat()
    _save_keys(keys)
    return {"ok": True}


@app.get("/api/signals")
def api_signals(request: Request):
    ok_sess, is_admin, _, exp_iso = _get_session(request)
    if not ok_sess:
        raise HTTPException(status_code=401, detail="Unauthorized")
    signals = _load_jsonl(SIGNALS_FILE)
    outcomes_list = _load_jsonl(OUTCOMES_FILE)
    outcomes = {o["signal_id"]: bool(o["hit_tp1"]) for o in outcomes_list if "signal_id" in o}

    enriched = []
    cnt_enter = cnt_watch = cnt_skip = 0
    wins = losses = 0
    for s in reversed(signals[-200:]):
        sid = s.get("signal_id", "")
        dec = s.get("decision", "")
        if dec == "VÀO LỆNH":
            cnt_enter += 1
        elif dec == "CÂN NHẮC":
            cnt_watch += 1
        elif dec == "BỎ QUA":
            cnt_skip += 1
        out = outcomes.get(sid)
        if out is True:
            wins += 1
        elif out is False:
            losses += 1
        row = {k: v for k, v in s.items() if k != "secret"}
        row["outcome"] = None if out is None else ("TP1" if out else "SL")
        enriched.append(row)

    total_out = wins + losses
    winrate = round(wins * 100.0 / total_out, 1) if total_out > 0 else None
    news_info = check_usd_high_impact_news(datetime.now(timezone.utc))
    return {
        "ok": True,
        "model": AI_MODEL,
        "is_admin": is_admin,
        "expires_at": exp_iso,
        "stats": {
            "total": len(signals),
            "enter": cnt_enter,
            "watch": cnt_watch,
            "skip": cnt_skip,
            "outcomes": total_out,
            "wins": wins,
            "losses": losses,
            "winrate": winrate,
            "ml_ready": total_out >= 40,
        },
        "news": news_info,
        "signals": enriched,
    }


DASHBOARD_HTML = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>AUTOBOT PRIME · AI Multi-Agent Dashboard</title>
<style>
  :root{--bg:#0b0f17;--card:#131a26;--card2:#1a2333;--line:#243044;--txt:#e6edf7;--muted:#8ea0bc;--green:#22c55e;--amber:#f59e0b;--red:#ef4444;--blue:#38bdf8}
  *{box-sizing:border-box}
  body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--txt);padding:16px}
  .wrap{max-width:1080px;margin:0 auto}
  header{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;margin-bottom:16px}
  .title{display:flex;align-items:center;gap:10px}
  .dot{width:10px;height:10px;border-radius:50%;background:var(--green);box-shadow:0 0 10px var(--green)}
  h1{font-size:20px;margin:0}
  .sub{font-size:12px;color:var(--muted)}
  .btn{background:var(--card2);border:1px solid var(--line);color:var(--txt);padding:7px 12px;border-radius:8px;cursor:pointer;font-size:13px}
  .btn:hover{border-color:var(--blue)}
  .btn.active{background:#0ea5e922;border-color:var(--blue);color:var(--blue)}
  .banner{background:#f59e0b1a;border:1px solid #f59e0b55;color:#fcd34d;padding:10px 14px;border-radius:10px;margin-bottom:14px;font-size:13px}
  .banner.danger{background:#ef444422;border-color:#ef444488;color:#fca5a5}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:16px}
  .kpi{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px}
  .kpi .lbl{font-size:12px;color:var(--muted);margin-bottom:4px}
  .kpi .val{font-size:22px;font-weight:700}
  .bar{height:6px;background:var(--card2);border-radius:99px;overflow:hidden;margin-top:6px}
  .bar>div{height:100%;background:linear-gradient(90deg,var(--blue),var(--green))}
  .filters{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;margin-bottom:12px}
  .sig{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;margin-bottom:10px}
  .sig-top{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between}
  .pill{display:inline-flex;align-items:center;gap:4px;font-size:12px;font-weight:700;padding:3px 9px;border-radius:99px}
  .pill.enter{background:#22c55e22;color:#4ade80;border:1px solid #22c55e55}
  .pill.watch{background:#f59e0b22;color:#fbbf24;border:1px solid #f59e0b55}
  .pill.skip{background:#ef444422;color:#f87171;border:1px solid #ef444455}
  .pill.side-buy{background:#38bdf822;color:#7dd3fc}
  .pill.side-sell{background:#f43f5e22;color:#fda4af}
  .score{font-size:20px;font-weight:800}
  .levels{display:flex;flex-wrap:wrap;gap:14px;margin:10px 0;font-size:13px;color:var(--muted)}
  .levels b{color:var(--txt);font-weight:600}
  .agents{display:grid;gap:6px;background:var(--card2);border:1px solid var(--line);border-radius:10px;padding:10px;font-size:13px;line-height:1.45}
  .actions{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:10px}
  .btn-tp{border-color:#22c55e66;color:#4ade80}
  .btn-sl{border-color:#ef444466;color:#f87171}
  details{margin-top:8px;font-size:12px;color:var(--muted)}
  summary{cursor:pointer;color:var(--blue)}
  .empty{text-align:center;color:var(--muted);padding:36px 12px;background:var(--card);border:1px dashed var(--line);border-radius:12px}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title">
      <span class="dot"></span>
      <div>
        <h1>AUTOBOT PRIME · AI Multi-Agent</h1>
        <div class="sub" id="subtitle">Đang tải dữ liệu...</div>
      </div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <a class="btn" href="/chart" style="text-decoration:none;border-color:#f5c54288;color:#f5c542">📊 Nến thường</a>
      <button class="btn" id="redeemBtn" style="border-color:#38bdf866;color:#7dd3fc" onclick="redeemKey()">🔑 Nhập Key</button>
      <button class="btn" id="adminBtn" style="display:none;border-color:#a855f766;color:#d8b4fe" onclick="toggleAdmin()">⚙️ Quản lý Key</button>
      <button class="btn" onclick="loadData()">↻ Làm mới</button>
      <button class="btn" onclick="logout()">Đăng xuất</button>
    </div>
  </header>

  <div id="adminPanel" style="display:none;margin-bottom:16px" class="sig">
    <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;margin-bottom:10px">
      <b>🔑 Tạo &amp; Quản lý License Key</b>
      <span class="sub">Ghi chú: key lưu trong <code>data/keys.json</code> (reset nếu Render restart free).</span>
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px">
      <input id="keyNote" placeholder="Ghi chú (vd: Anh Nam, khách Telegram)" style="flex:1;min-width:180px;background:#0b0f17;border:1px solid var(--line);color:var(--txt);padding:8px 10px;border-radius:8px"/>
      <button class="btn" onclick="createKey(1)">+ 1 ngày</button>
      <button class="btn" onclick="createKey(7)">+ 7 ngày</button>
      <button class="btn" onclick="createKey(30)">+ 1 tháng</button>
      <button class="btn" onclick="createKey(90)">+ 3 tháng</button>
      <button class="btn" onclick="createKey(0)">+ Vĩnh viễn</button>
    </div>
    <div id="keyList" class="sub">Đang tải danh sách key...</div>
  </div>

  <div id="newsBanner"></div>
  <div class="grid" id="kpis"></div>

  <div class="sig" style="padding:10px;margin-bottom:16px">
    <div class="sig-top" style="margin-bottom:8px">
      <div style="font-size:13px;font-weight:700">📈 Biểu đồ trực tiếp OANDA:XAUUSD</div>
      <div style="display:flex;gap:6px;flex-wrap:wrap" id="tfBtns">
        <button class="btn active" data-tf="3" onclick="setTF('3')">M3</button>
        <button class="btn" data-tf="6" onclick="setTF('6')">M6</button>
        <button class="btn" data-tf="15" onclick="setTF('15')">M15</button>
        <button class="btn" data-tf="60" onclick="setTF('60')">H1</button>
        <a class="btn" href="https://vn.tradingview.com/chart/SaMrtXwh/" target="_blank" rel="noopener" style="text-decoration:none;border-color:#38bdf866;color:#7dd3fc">Mở TradingView ↗</a>
      </div>
    </div>
    <div id="tv_chart_wrap" style="height:440px;width:100%;border-radius:8px;overflow:hidden;border:1px solid var(--line)"></div>
    <div id="activePlan" style="margin-top:10px"></div>
  </div>

  <div class="filters">
    <div style="display:flex;gap:6px;flex-wrap:wrap" id="filterBtns">
      <button class="btn active" data-f="ALL" onclick="setFilter('ALL')">Tất cả</button>
      <button class="btn" data-f="VÀO LỆNH" onclick="setFilter('VÀO LỆNH')">🟢 VÀO LỆNH</button>
      <button class="btn" data-f="CÂN NHẮC" onclick="setFilter('CÂN NHẮC')">🟡 CÂN NHẮC</button>
      <button class="btn" data-f="BỎ QUA" onclick="setFilter('BỎ QUA')">🔴 BỎ QUA</button>
    </div>
    <div class="sub" id="lastSync">Tự cập nhật mỗi 15s</div>
  </div>

  <div id="list"></div>
</div>

<script src="https://s3.tradingview.com/tv.js"></script>
<script>
let curFilter = 'ALL';
let curTF = '3';
let cachedData = null;

function mountChart(tf){
  const box = document.getElementById('tv_chart_wrap');
  if(!box || typeof TradingView === 'undefined') return;
  box.innerHTML = '<div id="tv_chart_inner" style="height:100%;width:100%"></div>';
  new TradingView.widget({
    autosize: true,
    symbol: 'OANDA:XAUUSD',
    interval: tf,
    timezone: 'Asia/Ho_Chi_Minh',
    theme: 'dark',
    style: '1',
    locale: 'vi_VN',
    enable_publishing: false,
    hide_side_toolbar: false,
    allow_symbol_change: true,
    container_id: 'tv_chart_inner'
  });
}
function setTF(tf){
  curTF = tf;
  document.querySelectorAll('#tfBtns .btn').forEach(b=>b.classList.toggle('active', b.dataset.tf===tf));
  mountChart(tf);
}

function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function setFilter(f){
  curFilter = f;
  document.querySelectorAll('#filterBtns .btn').forEach(b=>b.classList.toggle('active', b.dataset.f===f));
  render();
}
async function logout(){
  await fetch('/api/auth/logout',{method:'POST'});
  location.reload();
}
async function redeemKey(){
  const k = (prompt('Nhập License Key để kích hoạt / gia hạn:')||'').trim();
  if(!k) return;
  const r = await fetch('/api/auth/redeem-key',{
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({key:k})
  });
  const d = await r.json().catch(()=>({}));
  if(!r.ok){alert(d.detail||'Key không hợp lệ.');return;}
  alert('Kích hoạt thành công!' + (d.expires_at ? ' HSD: ' + d.expires_at.slice(0,16).replace('T',' ') + ' VN' : ' (Vĩnh viễn)'));
  location.reload();
}
function toggleAdmin(){
  const p = document.getElementById('adminPanel');
  const show = p.style.display === 'none';
  p.style.display = show ? 'block' : 'none';
  if(show) loadKeys();
}
async function createKey(days){
  const note = document.getElementById('keyNote').value.trim();
  const r = await fetch('/api/admin/keys',{
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({note, days})
  });
  const d = await r.json();
  if(!r.ok){alert(d.detail||'Lỗi tạo key');return;}
  document.getElementById('keyNote').value = '';
  try{await navigator.clipboard.writeText(d.key);}catch(e){}
  alert('Đã tạo & copy key: ' + d.key + (d.expires_at ? ' | Hết hạn: ' + d.expires_at.slice(0,16).replace('T',' ') : ' | Thời hạn: Vĩnh viễn'));
  loadKeys();
}
async function updateKey(key, action){
  if(action==='delete' && !confirm('Xóa key '+key+'?')) return;
  await fetch('/api/admin/keys/update',{
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({key, action})
  });
  loadKeys();
}
async function copyKey(k){
  try{await navigator.clipboard.writeText(k);alert('Đã copy: '+k);}catch(e){prompt('Copy key:',k);}
}
async function loadKeys(){
  const r = await fetch('/api/admin/keys');
  if(!r.ok) return;
  const d = await r.json();
  const box = document.getElementById('keyList');
  if(!d.keys.length){box.innerHTML='Chưa có key nào. Bấm nút "+ 1 ngày / + 1 tháng" ở trên để tạo.';return;}
  box.innerHTML = d.keys.map(k => {
    const expTxt = k.expires_at ? k.expires_at.slice(0,16).replace('T',' ') + ' VN' : 'Vĩnh viễn';
    const stBadge = k.disabled ? '<span class="pill skip">Đã khóa</span>' : (k.expired ? '<span class="pill watch">Hết hạn</span>' : '<span class="pill enter">Hoạt động</span>');
    return `<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;padding:8px 10px;border:1px solid var(--line);border-radius:8px;margin-top:6px;background:var(--card2)">
      <div><code style="color:#7dd3fc;font-size:13px">${esc(k.key)}</code> ${stBadge} <span class="sub">· ${esc(k.note||'Không ghi chú')} · HSD: ${esc(expTxt)}</span></div>
      <div style="display:flex;gap:6px">
        <button class="btn" onclick="copyKey('${esc(k.key)}')">Copy</button>
        <button class="btn" onclick="updateKey('${esc(k.key)}','extend30')">+30 ngày</button>
        <button class="btn" onclick="updateKey('${esc(k.key)}','toggle')">${k.disabled?'Mở':'Khóa'}</button>
        <button class="btn btn-sl" onclick="updateKey('${esc(k.key)}','delete')">Xóa</button>
      </div>
    </div>`;
  }).join('');
}
async function markOutcome(id, hitTp1){
  const r = await fetch('/outcome',{
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({secret:'', signal_id:id, hit_tp1:hitTp1})
  });
  if(!r.ok){alert('Chỉ Admin mới chấm được kết quả TP1 / SL');return;}
  await loadData();
}
function render(){
  if(!cachedData) return;
  const st = cachedData.stats;
  const nw = cachedData.news || {};
  const expLabel = cachedData.is_admin ? 'Admin' : (cachedData.expires_at ? 'HSD: ' + cachedData.expires_at.slice(0,16).replace('T',' ') + ' VN' : 'Key vĩnh viễn');
  document.getElementById('adminBtn').style.display = cachedData.is_admin ? 'inline-block' : 'none';
  document.getElementById('subtitle').textContent =
    `Model: ${cachedData.model} · Engine: ${st.ml_ready ? 'ML+AGENTS' : 'HEURISTIC+AGENTS'} · ${expLabel}`;
  const nb = document.getElementById('newsBanner');
  if(nw.in_window){
    const w = nw.minutes_away>=0 ? `sau ${nw.minutes_away} phút` : `đã ra ${Math.abs(nw.minutes_away)} phút trước`;
    nb.innerHTML = `<div class="banner danger">⚠️ <b>Đang trong vùng TIN ĐỎ USD:</b> ${esc(nw.title)} (${w})</div>`;
  } else if(nw.title){
    const h = Math.abs(nw.minutes_away);
    const w = nw.minutes_away>=0 ? `sau ${h}p` : `cách đây ${h}p`;
    nb.innerHTML = `<div class="banner">📰 Tin đỏ USD gần nhất: <b>${esc(nw.title)}</b> (${w}) — Ngoài vùng ±45p.</div>`;
  } else {
    nb.innerHTML = '';
  }
  const pctML = Math.min(100, Math.round(st.outcomes * 100 / 40));
  document.getElementById('kpis').innerHTML = `
    <div class="kpi"><div class="lbl">Tổng tín hiệu</div><div class="val">${st.total}</div></div>
    <div class="kpi"><div class="lbl">🟢 VÀO LỆNH</div><div class="val" style="color:var(--green)">${st.enter}</div></div>
    <div class="kpi"><div class="lbl">🟡 CÂN NHẮC</div><div class="val" style="color:var(--amber)">${st.watch}</div></div>
    <div class="kpi"><div class="lbl">🔴 BỎ QUA</div><div class="val" style="color:var(--red)">${st.skip}</div></div>
    <div class="kpi"><div class="lbl">Winrate thực tế</div><div class="val" style="color:var(--blue)">${st.winrate===null?'—':st.winrate+'%'}</div><div class="sub">${st.wins} TP1 / ${st.losses} SL</div></div>
    <div class="kpi"><div class="lbl">Tiến độ bật ML</div><div class="val">${st.outcomes}/40</div><div class="bar"><div style="width:${pctML}%"></div></div></div>
  `;
  const items = cachedData.signals.filter(s => curFilter==='ALL' || s.decision===curFilter);
  const el = document.getElementById('list');
  const ap = document.getElementById('activePlan');
  const latest = (cachedData.signals && cachedData.signals.length) ? cachedData.signals[0] : null;
  if(ap){
    if(latest && latest.entry != null && latest.sl != null && latest.tp1 != null){
      const levels = [
        {k:'TP3', v:latest.tp3, c:'#22c55e'},
        {k:'TP2', v:latest.tp2, c:'#f59e0b'},
        {k:'TP1', v:latest.tp1, c:'#38bdf8'},
        {k:'ENTRY', v:latest.entry, c:'#e6edf7'},
        {k:'SL', v:latest.sl, c:'#ef4444'},
      ].filter(x=>x.v!=null);
      const nums = levels.map(x=>Number(x.v));
      const mn = Math.min(...nums), mx = Math.max(...nums), span = Math.max(mx-mn, 0.01);
      const barHtml = levels.map(x=>{
        const p = Math.round((Number(x.v)-mn)*100/span);
        return `<div style="display:grid;grid-template-columns:56px 1fr 78px;gap:8px;align-items:center;font-size:12px">
          <b style="color:${x.c}">${x.k}</b>
          <div style="height:8px;background:#0b0f17;border-radius:99px;position:relative;border:1px solid var(--line)">
            <div style="position:absolute;left:${Math.max(0,Math.min(96,p))}%;top:-2px;width:10px;height:10px;border-radius:50%;background:${x.c};transform:translateX(-50%)"></div>
          </div>
          <span style="text-align:right;font-variant-numeric:tabular-nums"><b>${esc(x.v)}</b></span>
        </div>`;
      }).join('');
      const dc = latest.decision==='VÀO LỆNH'?'enter':(latest.decision==='CÂN NHẮC'?'watch':'skip');
      ap.innerHTML = `<div style="background:var(--card2);border:1px solid var(--line);border-radius:10px;padding:10px 12px">
        <div class="sig-top" style="margin-bottom:8px">
          <div style="font-size:13px;font-weight:700">🎯 Mức Entry / SL / TP lệnh mới nhất · ${esc(latest.event)} ${esc(latest.symbol)} M${esc(latest.timeframe)}</div>
          <span class="pill ${dc}">${esc(latest.decision)} · ${latest.score}%</span>
        </div>
        <div style="display:grid;gap:6px">${barHtml}</div>
      </div>`;
    } else {
      ap.innerHTML = `<div class="sub" style="padding:6px 2px">🎯 Chưa có lệnh mới nào để vẽ mức <b>Entry / SL / TP1 / TP2 / TP3</b> — sẽ tự hiện ngay khi TradingView bắn tín hiệu.</div>`;
    }
  }
  if(!items.length){
    el.innerHTML = `<div class="empty">Chưa có tín hiệu nào khớp bộ lọc. Khi TradingView bắn lệnh về, tín hiệu sẽ tự hiện tại đây!</div>`;
    return;
  }
  el.innerHTML = items.map(s => {
    const dc = s.decision==='VÀO LỆNH'?'enter':(s.decision==='CÂN NHẮC'?'watch':'skip');
    const sc = s.event==='BUY'?'side-buy':'side-sell';
    const hasAg = s.bull || s.bear || s.judge;
    const outBadge = s.outcome==='TP1'
      ? `<span class="pill enter">✅ ĐÃ CHỐT TP1</span>`
      : (s.outcome==='SL' ? `<span class="pill skip">❌ DÍNH SL</span>` : (cachedData.is_admin ? `
          <button class="btn btn-tp" onclick="markOutcome('${esc(s.signal_id)}',true)">✅ Chạm TP1</button>
          <button class="btn btn-sl" onclick="markOutcome('${esc(s.signal_id)}',false)">❌ Dính SL</button>
        ` : `<span class="sub">Đang theo dõi</span>`));
    return `
      <div class="sig">
        <div class="sig-top">
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
            <span class="pill ${dc}">${esc(s.decision)}</span>
            <span class="pill ${sc}">${esc(s.event)} ${esc(s.symbol)} M${esc(s.timeframe)}</span>
            <span class="sub">${esc(s.ts_vn)} VN · ${esc(s.engine)}</span>
          </div>
          <div class="score" style="color:${dc==='enter'?'var(--green)':(dc==='watch'?'var(--amber)':'var(--red)')}">${s.score}%</div>
        </div>
        <div class="levels">
          <span>Entry: <b>${esc(s.entry)}</b></span>
          <span>SL: <b>${esc(s.sl??'—')}</b></span>
          <span>TP1: <b>${esc(s.tp1??'—')}</b></span>
          <span>TP2: <b>${esc(s.tp2??'—')}</b></span>
          <span>TP3: <b>${esc(s.tp3??'—')}</b></span>
          <span>ADX: <b>${esc(s.adx??'—')}</b></span>
          <span>RSI: <b>${esc(s.rsi??'—')}</b></span>
        </div>
        ${hasAg ? `<div class="agents">
          <div>🟢 <b>Bull:</b> ${esc(s.bull)}</div>
          <div>🔴 <b>Bear:</b> ${esc(s.bear)}</div>
          <div>⚖️ <b>Trọng tài:</b> ${esc(s.judge)}</div>
        </div>` : ''}
        <div class="actions">${outBadge}<span class="sub">ID: ${esc(s.signal_id)}</span></div>
        ${(s.reasons&&s.reasons.length)?`<details><summary>Xem chỉ số & lý do chi tiết (${s.reasons.length})</summary><ul>${s.reasons.map(r=>`<li>${esc(r)}</li>`).join('')}</ul></details>`:''}
      </div>`;
  }).join('');
}
async function loadData(){
  try{
    const r = await fetch('/api/signals');
    if(r.status===401){location.reload();return;}
    cachedData = await r.json();
    document.getElementById('lastSync').textContent = 'Cập nhật lúc ' + new Date().toLocaleTimeString('vi-VN');
    render();
  }catch(e){
    document.getElementById('lastSync').textContent = 'Lỗi tải dữ liệu';
  }
}
mountChart(curTF);
loadData();
setInterval(loadData, 15000);
</script>
</body>
</html>
"""


LOGIN_HTML = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Đăng nhập · AUTOBOT PRIME AI</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0b0f17;color:#e6edf7;padding:16px}
  .card{width:100%;max-width:400px;background:#131a26;border:1px solid #243044;border-radius:16px;padding:28px 24px;box-shadow:0 20px 50px rgba(0,0,0,.45)}
  h1{margin:0 0 6px;font-size:21px;text-align:center}
  p{margin:0 0 18px;font-size:13px;color:#8ea0bc;text-align:center}
  .tabs{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:16px}
  .tab{background:#0b0f17;border:1px solid #243044;color:#8ea0bc;padding:9px;border-radius:8px;font-size:13px;font-weight:600;cursor:pointer}
  .tab.active{background:#0ea5e922;border-color:#38bdf8;color:#7dd3fc}
  input{width:100%;background:#0b0f17;border:1px solid #243044;color:#e6edf7;padding:11px 13px;border-radius:10px;font-size:14px;margin-bottom:10px;outline:none}
  input:focus{border-color:#38bdf8}
  .btn-main{width:100%;background:linear-gradient(90deg,#0ea5e9,#22c55e);color:#041016;font-weight:700;border:none;border-radius:10px;padding:12px;font-size:14px;cursor:pointer;margin-top:4px}
  .err{color:#f87171;font-size:12px;margin-top:10px;text-align:center;min-height:18px}
  .ok{color:#4ade80;font-size:12px;margin-top:10px;text-align:center}
  .pane{display:none}.pane.active{display:block}
</style>
</head>
<body>
<div class="card">
  <h1>🔐 AUTOBOT PRIME AI</h1>
  <p>Đăng nhập bằng tài khoản của bạn để vào Dashboard.</p>
  <div class="tabs">
    <button class="tab active" onclick="showTab('login',this)">Đăng nhập</button>
    <button class="tab" onclick="showTab('reg',this)">Đăng ký</button>
  </div>

  <form id="pane-login" class="pane active" onsubmit="doAccLogin(event)">
    <input id="liEmail" type="text" placeholder="Email hoặc tên tài khoản" autofocus required/>
    <input id="liPass" type="password" placeholder="Mật khẩu" required/>
    <button class="btn-main" type="submit">Đăng nhập</button>
  </form>

  <form id="pane-reg" class="pane" onsubmit="doRegister(event)">
    <input id="rgName" type="text" placeholder="Tên hiển thị (tùy chọn)"/>
    <input id="rgEmail" type="text" placeholder="Email hoặc tên tài khoản" required/>
    <input id="rgPass" type="password" placeholder="Mật khẩu (>= 6 ký tự)" required/>
    <button class="btn-main" type="submit">Tạo tài khoản (Tặng 7 ngày dùng thử)</button>
  </form>

  <div class="err" id="msg"></div>
</div>
<script>
function showTab(t, btn){
  document.querySelectorAll('.tab').forEach(b=>b.classList.remove('active'));
  document.querySelectorAll('.pane').forEach(p=>p.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('pane-'+t).classList.add('active');
  document.getElementById('msg').textContent='';
}
function setMsg(txt, ok){
  const el = document.getElementById('msg');
  el.className = ok ? 'ok' : 'err';
  el.textContent = txt;
}
async function doAccLogin(e){
  e.preventDefault();
  const r = await fetch('/api/auth/login-account',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email:liEmail.value.trim(),password:liPass.value})});
  const d = await r.json().catch(()=>({}));
  if(!r.ok){setMsg(d.detail||'Sai tài khoản hoặc mật khẩu.');return;}
  location.href='/';
}
async function doRegister(e){
  e.preventDefault();
  const r = await fetch('/api/auth/register',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:rgName.value.trim(),email:rgEmail.value.trim(),password:rgPass.value})});
  const d = await r.json().catch(()=>({}));
  if(!r.ok){setMsg(d.detail||'Không tạo được tài khoản.');return;}
  location.href='/';
}
</script>
</body>
</html>
"""


LOCKED_HTML = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Kích hoạt Key · AUTOBOT PRIME AI</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0b0f17;color:#e6edf7;padding:16px}
  .card{width:100%;max-width:420px;background:#131a26;border:1px solid #243044;border-radius:16px;padding:28px 24px;box-shadow:0 20px 50px rgba(0,0,0,.45);text-align:center}
  h1{margin:0 0 8px;font-size:20px}
  p{margin:0 0 18px;font-size:13px;color:#8ea0bc;line-height:1.5}
  input{width:100%;background:#0b0f17;border:1px solid #243044;color:#e6edf7;padding:11px 13px;border-radius:10px;font-size:14px;margin-bottom:10px;outline:none}
  .btn-main{width:100%;background:linear-gradient(90deg,#0ea5e9,#22c55e);color:#041016;font-weight:700;border:none;border-radius:10px;padding:12px;font-size:14px;cursor:pointer}
  .btn-out{margin-top:12px;background:transparent;border:1px solid #243044;color:#8ea0bc;padding:8px 14px;border-radius:8px;cursor:pointer}
  .err{color:#f87171;font-size:12px;margin-top:10px;min-height:18px}
</style>
</head>
<body>
<div class="card">
  <h1>🔑 Cần kích hoạt License Key</h1>
  <p>Tài khoản của bạn đã hết <b>7 ngày dùng thử miễn phí</b> hoặc key đã hết hạn. Vui lòng nhập License Key để mở khóa toàn bộ tính năng Dashboard.</p>
  <form onsubmit="redeem(event)">
    <input id="rk" placeholder="Nhập License Key (vd: ABP-XXXXXXXX)..." required autofocus/>
    <button class="btn-main" type="submit">Kích hoạt &amp; Mở khóa</button>
    <div class="err" id="err"></div>
  </form>
  <button class="btn-out" onclick="fetch('/api/auth/logout',{method:'POST'}).then(()=>location.href='/')">Đăng xuất</button>
</div>
<script>
async function redeem(e){
  e.preventDefault();
  const r = await fetch('/api/auth/redeem-key',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({key:rk.value.trim()})});
  const d = await r.json().catch(()=>({}));
  if(!r.ok){err.textContent = d.detail || 'Key không hợp lệ.';return;}
  location.href='/';
}
</script>
</body>
</html>
"""


# ─── BIỂU ĐỒ NẾN THƯỜNG REALTIME (/chart): ƯU TIÊN MT5, DỰ PHÒNG PAXGUSDT ─────
_MT5_CANDLES: dict[str, dict] = {}
MT5_FEED_STALE_SEC = 90


class CandleBar(BaseModel):
    time: int
    open: float
    high: float
    low: float
    close: float


class CandleUploadPayload(BaseModel):
    secret: Optional[str] = None
    symbol: str = "XAUUSD"
    tf: str = "3"
    candles: list[CandleBar]


@app.post("/api/candles")
def upload_candles(payload: CandleUploadPayload):
    _check_secret(payload.secret)
    tf = str(payload.tf).strip()
    bars = sorted(
        [{"time": int(c.time), "open": float(c.open), "high": float(c.high), "low": float(c.low), "close": float(c.close)} for c in payload.candles],
        key=lambda x: x["time"],
    )
    # Loại trùng timestamp nếu có
    dedup = []
    for b in bars:
        if dedup and dedup[-1]["time"] == b["time"]:
            dedup[-1] = b
        else:
            dedup.append(b)
    _MT5_CANDLES[tf] = {
        "updated_at": time.time(),
        "symbol": payload.symbol,
        "candles": dedup[-300:],
    }
    return {"ok": True, "tf": tf, "count": len(_MT5_CANDLES[tf]["candles"])}


@app.get("/api/candles")
def get_candles(request: Request, tf: str = "3"):
    ok, _, _, _ = _get_session(request)
    if not ok:
        raise HTTPException(status_code=401, detail="Unauthorized")
    entry = _MT5_CANDLES.get(str(tf).strip())
    if entry and (time.time() - entry["updated_at"]) <= MT5_FEED_STALE_SEC and entry["candles"]:
        return {
            "source": "mt5",
            "symbol": entry["symbol"],
            "age_sec": round(time.time() - entry["updated_at"], 1),
            "candles": entry["candles"],
        }
    return {"source": "none", "symbol": "PAXGUSDT", "age_sec": None, "candles": []}


CHART_HTML = r"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1"/>
<title>AUTOBOT PRIME · Biểu đồ Nến Thường Realtime</title>
<style>
  :root{--bg:#0b0d12;--card:#12161f;--line:#262d3d;--txt:#f1f5f9;--muted:#94a3b8;--gold:#f5c542;--green:#22c55e;--red:#ef4444;--blue:#38bdf8}
  *{box-sizing:border-box}
  html,body{margin:0;height:100%;background:var(--bg);color:var(--txt);font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
  .app{display:flex;flex-direction:column;height:100vh;max-width:1280px;margin:0 auto}
  .topbar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;padding:10px 12px;background:#0e121a;border-bottom:1px solid var(--line)}
  .sym{display:flex;align-items:center;gap:8px}
  .coin{width:28px;height:28px;border-radius:50%;border:1.5px solid var(--gold);color:var(--gold);display:flex;align-items:center;justify-content:center;font-weight:800;font-size:11px;background:#1a170c}
  .price{font-size:20px;font-weight:800;letter-spacing:.3px;font-variant-numeric:tabular-nums}
  .src{font-size:11px;padding:3px 8px;border-radius:999px;font-weight:700;border:1px solid var(--line)}
  .src.mt5{color:#4ade80;border-color:#22c55e55;background:#22c55e18}
  .src.paxg{color:var(--gold);border-color:#f5c54255;background:#f5c54218}
  .ohlc{font-size:11px;color:var(--muted);font-variant-numeric:tabular-nums}
  .tbar{display:flex;gap:6px;flex-wrap:wrap;padding:8px 12px;background:#0c0f16;border-bottom:1px solid var(--line);align-items:center}
  .btn{background:#151a24;border:1px solid #2b3345;color:#cbd5e1;padding:6px 12px;border-radius:8px;font-size:12px;font-weight:700;cursor:pointer;text-decoration:none}
  .btn.tf.active{background:linear-gradient(180deg,#ffd55c,#d99e14);color:#111;border-color:#ffd55c}
  .btn.tog.on{border-color:#f5c54288;color:#ffd55c;background:#f5c54214}
  .spacer{flex:1}
  #chartWrap{position:relative;flex:1;min-height:360px;width:100%;background:var(--bg)}
  #chart{position:absolute;inset:0}
  .sigbar{padding:10px 12px;background:#0e121a;border-top:1px solid var(--line);display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}
  .lvls{display:flex;gap:6px;flex-wrap:wrap;font-size:12px;font-variant-numeric:tabular-nums}
  .chip{padding:4px 8px;border-radius:6px;font-weight:700;background:#151a24;border:1px solid var(--line)}
  .chip.entry{color:var(--blue);border-color:#38bdf855}
  .chip.sl{color:#f87171;border-color:#ef444455}
  .chip.tp{color:#4ade80;border-color:#22c55e55}
  .muted{font-size:11px;color:var(--muted)}
  .dec{font-size:12px;font-weight:800;padding:4px 10px;border-radius:999px}
  .dec.enter{background:#22c55e22;color:#4ade80;border:1px solid #22c55e66}
  .dec.watch{background:#f59e0b22;color:#fbbf24;border:1px solid #f59e0b66}
  .dec.skip{background:#ef444422;color:#f87171;border:1px solid #ef444466}
</style>
</head>
<body>
<div class="app">
  <div class="topbar">
    <div class="sym">
      <div class="coin">Au</div>
      <div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <b id="symName" style="font-size:14px">XAUUSD</b>
          <span class="price" id="livePrice">--</span>
          <span class="src paxg" id="srcBadge">● Đang tải...</span>
        </div>
        <div class="ohlc" id="ohlcBar">H: --  L: --  O: --  C: --</div>
      </div>
    </div>
    <div style="display:flex;gap:6px">
      <a class="btn" href="/">← Dashboard</a>
    </div>
  </div>

  <div class="tbar">
    <button class="btn tf" data-tf="1" onclick="switchTF('1')">M1</button>
    <button class="btn tf active" data-tf="3" onclick="switchTF('3')">M3</button>
    <button class="btn tf" data-tf="5" onclick="switchTF('5')">M5</button>
    <button class="btn tf" data-tf="15" onclick="switchTF('15')">M15</button>
    <button class="btn tf" data-tf="60" onclick="switchTF('60')">H1</button>
    <div class="spacer"></div>
    <button class="btn tog on" id="btnEma" onclick="toggleEMA()">✓ EMA 9/21</button>
    <button class="btn tog on" id="btnLvl" onclick="toggleLevels()">✓ ENTRY / SL / TP</button>
  </div>

  <div id="chartWrap"><div id="chart"></div></div>

  <div class="sigbar" id="sigBar">
    <span class="muted">Đang tải tín hiệu gần nhất từ AUTOBOT PRIME AI...</span>
  </div>
</div>

<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<script>
const TF_MAP = {'1':'1m','3':'3m','5':'5m','15':'15m','60':'1h'};
let curTF = '3';
let curSource = 'none';
let showEMA = true;
let showLevels = true;
let ws = null;
let mt5Timer = null;
let lastCandles = [];
let priceLines = [];
let latestSignal = null;

const el = document.getElementById('chart');
const chart = LightweightCharts.createChart(el, {
  layout: { background: { color: '#0b0d12' }, textColor: '#cbd5e1', fontSize: 11 },
  grid: { vertLines: { color: '#181e2a' }, horzLines: { color: '#181e2a' } },
  crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
  rightPriceScale: { borderColor: '#262d3d' },
  timeScale: { borderColor: '#262d3d', timeVisible: true, secondsVisible: false },
  localization: { locale: 'vi-VN' },
});
const candleSeries = chart.addCandlestickSeries({
  upColor: '#22c55e', downColor: '#ef4444',
  borderUpColor: '#22c55e', borderDownColor: '#ef4444',
  wickUpColor: '#22c55e', wickDownColor: '#ef4444',
  priceFormat: { type: 'price', precision: 2, minMove: 0.01 }
});
const emaFastSeries = chart.addLineSeries({ color: '#38bdf8', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false });
const emaSlowSeries = chart.addLineSeries({ color: '#f5c542', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false });

function resizeChart(){
  const w = document.getElementById('chartWrap');
  chart.applyOptions({ width: w.clientWidth, height: w.clientHeight });
}
window.addEventListener('resize', resizeChart);
setTimeout(resizeChart, 50);

function calcEMA(bars, period){
  if(!bars.length) return [];
  const k = 2 / (period + 1);
  let e = bars[0].close;
  return bars.map((b, i) => {
    e = i === 0 ? b.close : (b.close * k + e * (1 - k));
    return { time: b.time, value: Number(e.toFixed(2)) };
  });
}

function updateOverlays(){
  if(showEMA && lastCandles.length){
    emaFastSeries.setData(calcEMA(lastCandles, 9));
    emaSlowSeries.setData(calcEMA(lastCandles, 21));
  } else {
    emaFastSeries.setData([]);
    emaSlowSeries.setData([]);
  }
}

function updateHeader(bar){
  if(!bar) return;
  document.getElementById('livePrice').textContent = Number(bar.close).toFixed(2);
  document.getElementById('livePrice').style.color = bar.close >= bar.open ? '#4ade80' : '#f87171';
  document.getElementById('ohlcBar').textContent =
    'O: ' + bar.open.toFixed(2) + '  H: ' + bar.high.toFixed(2) + '  L: ' + bar.low.toFixed(2) + '  C: ' + bar.close.toFixed(2);
}

function setSourceBadge(src, symbol){
  curSource = src;
  const b = document.getElementById('srcBadge');
  const s = document.getElementById('symName');
  if(src === 'mt5'){
    b.className = 'src mt5';
    b.textContent = '● MT5 LIVE (Giá thật)';
    s.textContent = symbol || 'XAUUSD';
  } else {
    b.className = 'src paxg';
    b.textContent = '● PAXGUSDT (Dự phòng 24/7)';
    s.textContent = 'XAUUSD ≈ PAXG';
  }
}

function clearPriceLines(){
  priceLines.forEach(pl => { try{ candleSeries.removePriceLine(pl); }catch(e){} });
  priceLines = [];
}

function drawSignalLevels(sig){
  clearPriceLines();
  if(!showLevels || !sig) return;
  const defs = [
    { p: sig.sl,    t: 'SL',            c: '#ef4444', st: LightweightCharts.LineStyle.Solid,  w: 2 },
    { p: sig.entry, t: 'ENTRY ' + (sig.event||''), c: '#38bdf8', st: LightweightCharts.LineStyle.Solid, w: 2 },
    { p: sig.tp1,   t: 'TP1',           c: '#22c55e', st: LightweightCharts.LineStyle.Dashed, w: 1 },
    { p: sig.tp2,   t: 'TP2',           c: '#10b981', st: LightweightCharts.LineStyle.Dashed, w: 1 },
    { p: sig.tp3,   t: 'TP3',           c: '#4ade80', st: LightweightCharts.LineStyle.Solid,  w: 2 },
  ];
  defs.forEach(d => {
    if(d.p == null || isNaN(Number(d.p))) return;
    const pl = candleSeries.createPriceLine({
      price: Number(d.p), color: d.c, lineWidth: d.w, lineStyle: d.st,
      axisLabelVisible: true, title: d.t
    });
    priceLines.push(pl);
  });
}

function stopFeeds(){
  if(ws){ try{ ws.close(); }catch(e){} ws = null; }
  if(mt5Timer){ clearInterval(mt5Timer); mt5Timer = null; }
}

async function startBinanceFallback(tf){
  const iv = TF_MAP[tf] || '3m';
  try{
    const r = await fetch('https://api.binance.com/api/v3/klines?symbol=PAXGUSDT&interval=' + iv + '&limit=200');
    const raw = await r.json();
    const bars = raw.map(k => ({
      time: Math.floor(k[0] / 1000) + 7 * 3600,
      open: parseFloat(k[1]), high: parseFloat(k[2]),
      low: parseFloat(k[3]),  close: parseFloat(k[4])
    }));
    lastCandles = bars;
    candleSeries.setData(bars);
    updateOverlays();
    updateHeader(bars[bars.length - 1]);
    setSourceBadge('paxg', 'PAXGUSDT');
    chart.timeScale().fitContent();
  }catch(e){
    console.warn('Binance REST err', e);
  }
  try{
    ws = new WebSocket('wss://stream.binance.com:9443/ws/paxgusdt@kline_' + iv);
    ws.onmessage = (ev) => {
      if(curSource !== 'paxg') return;
      const msg = JSON.parse(ev.data);
      const k = msg.k;
      if(!k) return;
      const bar = {
        time: Math.floor(k.t / 1000) + 7 * 3600,
        open: parseFloat(k.o), high: parseFloat(k.h),
        low: parseFloat(k.l),  close: parseFloat(k.c)
      };
      candleSeries.update(bar);
      if(lastCandles.length && lastCandles[lastCandles.length-1].time === bar.time){
        lastCandles[lastCandles.length-1] = bar;
      } else {
        lastCandles.push(bar);
      }
      updateOverlays();
      updateHeader(bar);
    };
  }catch(e){
    console.warn('Binance WS err', e);
  }
}

async function tryLoadMT5(tf, initial){
  try{
    const r = await fetch('/api/candles?tf=' + encodeURIComponent(tf));
    if(r.status === 401){ location.href = '/'; return false; }
    const d = await r.json();
    if(d.source === 'mt5' && d.candles && d.candles.length){
      if(ws){ try{ ws.close(); }catch(e){} ws = null; }
      const bars = d.candles.map(b => ({
        time: b.time + 7 * 3600,
        open: b.open, high: b.high, low: b.low, close: b.close
      }));
      lastCandles = bars;
      candleSeries.setData(bars);
      updateOverlays();
      updateHeader(bars[bars.length - 1]);
      setSourceBadge('mt5', d.symbol);
      if(initial) chart.timeScale().fitContent();
      return true;
    }
  }catch(e){}
  return false;
}

async function loadFeed(tf){
  stopFeeds();
  const hasMT5 = await tryLoadMT5(tf, true);
  if(!hasMT5){
    await startBinanceFallback(tf);
  }
  mt5Timer = setInterval(async () => {
    const ok = await tryLoadMT5(curTF, false);
    if(!ok && curSource === 'mt5'){
      await startBinanceFallback(curTF);
    }
  }, 10000);
}

function switchTF(tf){
  curTF = tf;
  document.querySelectorAll('.btn.tf').forEach(b => b.classList.toggle('active', b.dataset.tf === tf));
  loadFeed(tf);
}
function toggleEMA(){
  showEMA = !showEMA;
  const b = document.getElementById('btnEma');
  b.classList.toggle('on', showEMA);
  b.textContent = (showEMA ? '✓ ' : '') + 'EMA 9/21';
  updateOverlays();
}
function toggleLevels(){
  showLevels = !showLevels;
  const b = document.getElementById('btnLvl');
  b.classList.toggle('on', showLevels);
  b.textContent = (showLevels ? '✓ ' : '') + 'ENTRY / SL / TP';
  drawSignalLevels(latestSignal);
}

async function loadSignals(){
  try{
    const r = await fetch('/api/signals');
    if(!r.ok) return;
    const d = await r.json();
    const bar = document.getElementById('sigBar');
    if(!d.signals || !d.signals.length){
      bar.innerHTML = '<span class="muted">Chưa có tín hiệu mới (nếu vừa deploy lại thì đợi tín hiệu kế tiếp).</span>';
      return;
    }
    const s = d.signals[0];
    latestSignal = s;
    drawSignalLevels(s);
    const cls = s.decision === 'VÀO LỆNH' ? 'enter' : (s.decision === 'CÂN NHẮC' ? 'watch' : 'skip');
    bar.innerHTML =
      '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">' +
        '<span class="dec ' + cls + '">' + (s.decision||'') + ' ' + Number(s.score||0).toFixed(1) + '%</span>' +
        '<b>' + (s.event||'') + ' ' + (s.symbol||'XAUUSD') + ' M' + (s.timeframe||'') + '</b>' +
        '<span class="muted">' + (s.ts_vn||'') + '</span>' +
      '</div>' +
      '<div class="lvls">' +
        '<span class="chip entry">Entry: ' + (s.entry??'—') + '</span>' +
        '<span class="chip sl">SL: ' + (s.sl??'—') + '</span>' +
        '<span class="chip tp">TP1: ' + (s.tp1??'—') + '</span>' +
        '<span class="chip tp">TP2: ' + (s.tp2??'—') + '</span>' +
        '<span class="chip tp">TP3: ' + (s.tp3??'—') + '</span>' +
      '</div>';
  }catch(e){}
}

loadFeed(curTF);
loadSignals();
setInterval(loadSignals, 10000);
</script>
</body>
</html>
"""


@app.get("/chart", response_class=HTMLResponse)
def chart_page(request: Request):
    logged_in, active, _, _, _ = _get_auth_identity(request)
    if not logged_in:
        return LOGIN_HTML
    if not active:
        return LOCKED_HTML
    return CHART_HTML


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    logged_in, active, _, _, _ = _get_auth_identity(request)
    if not logged_in:
        return LOGIN_HTML
    if not active:
        return LOCKED_HTML
    return DASHBOARD_HTML
