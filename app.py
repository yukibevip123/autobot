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
AI_MODEL = os.getenv("AI_MODEL", "claude-sonnet-5-6").strip()
AI_FALLBACK_MODELS = [m.strip() for m in os.getenv("AI_FALLBACK_MODELS", "claude-sonnet-5-6,claude-opus-5-6,gpt-6.3-astra").split(",") if m.strip()]
USE_HEURISTIC = os.getenv("USE_HEURISTIC", "false").strip().lower() == "true"
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = "postgresql://" + DATABASE_URL[len("postgres://"):]
_PG_READY = False
_PG_ERROR = ""
_ACTIVE_AI_MODEL = AI_MODEL
_MODELS_CACHE: dict = {"ts": 0.0, "models": []}
_LAST_FAILOVER_NOTICE: dict = {"pair": "", "ts": 0.0}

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
    entry: float = 0.0
    result: Optional[str] = None              # "TP1" | "TP2" | "TP3" | "SL" | "BE" | "SL+" khi event="OUTCOME"
    price: Optional[float] = None             # giá chạm TP/SL/BE thực tế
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
    # #2 Hình thái nến Heikin Ashi (cho chế độ phân tích song song Nến thường vs Nến HA)
    ha_body_ratio: Optional[float] = None
    ha_upper_wick_ratio: Optional[float] = None
    ha_lower_wick_ratio: Optional[float] = None
    ha_streak: Optional[int] = None           # số nến HA liên tiếp cùng chiều tín hiệu
    # #3 Trí thông minh bối cảnh: 30 nến thật gần nhất + cản lớn (PDH/PDL, H1)
    recent_bars: Optional[str] = None         # "O,H,L,C;O,H,L,C;..." (tối đa 30 nến thật đã đóng)
    pdh: Optional[float] = None               # Đỉnh ngày hôm qua (Previous Day High)
    pdl: Optional[float] = None               # Đáy ngày hôm qua (Previous Day Low)
    h1_res: Optional[float] = None            # Đỉnh 20 nến H1
    h1_sup: Optional[float] = None            # Đáy 20 nến H1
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


def _pg_connect():
    import psycopg2
    url = DATABASE_URL
    if "sslmode=" not in url and "localhost" not in url and "127.0.0.1" not in url:
        return psycopg2.connect(url, sslmode="require", connect_timeout=8)
    return psycopg2.connect(url, connect_timeout=8)


def _init_pg() -> bool:
    """Tạo bảng Postgres tự động khi có DATABASE_URL (tương thích Neon / Supabase / Render Postgres)."""
    global _PG_READY, _PG_ERROR
    if not DATABASE_URL:
        return False
    if _PG_READY:
        return True
    try:
        conn = _pg_connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS autobot_signals (
                            id SERIAL PRIMARY KEY,
                            signal_id TEXT,
                            ts_vn TEXT,
                            payload JSONB NOT NULL,
                            created_at TIMESTAMPTZ DEFAULT NOW()
                        )
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS autobot_outcomes (
                            id SERIAL PRIMARY KEY,
                            signal_id TEXT,
                            hit_tp1 BOOLEAN,
                            result TEXT,
                            auto_flag BOOLEAN,
                            ts_vn TEXT,
                            payload JSONB NOT NULL,
                            created_at TIMESTAMPTZ DEFAULT NOW()
                        )
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS autobot_kv (
                            store_key TEXT PRIMARY KEY,
                            value JSONB NOT NULL,
                            updated_at TIMESTAMPTZ DEFAULT NOW()
                        )
                        """
                    )
            _PG_READY = True
            _PG_ERROR = ""
            return True
        finally:
            conn.close()
    except Exception as exc:
        _PG_ERROR = f"{type(exc).__name__}: {str(exc)[:160]}"
        print(f"[PG INIT WARN] {_PG_ERROR}")
        return False


def _kv_load(store_key: str, fallback_file: Path) -> dict:
    if _init_pg():
        try:
            conn = _pg_connect()
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT value FROM autobot_kv WHERE store_key = %s", (store_key,))
                    row = cur.fetchone()
                    if row and isinstance(row[0], dict):
                        return row[0]
                    return {}
            finally:
                conn.close()
        except Exception as exc:
            print(f"[PG KV LOAD WARN] {store_key}: {exc}")
    if not fallback_file.exists():
        return {}
    try:
        return json.loads(fallback_file.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _kv_save(store_key: str, data: dict, fallback_file: Path) -> None:
    if _init_pg():
        try:
            conn = _pg_connect()
            try:
                with conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO autobot_kv (store_key, value, updated_at)
                            VALUES (%s, %s::jsonb, NOW())
                            ON CONFLICT (store_key) DO UPDATE
                            SET value = EXCLUDED.value, updated_at = NOW()
                            """,
                            (store_key, json.dumps(data, ensure_ascii=False)),
                        )
                return
            finally:
                conn.close()
        except Exception as exc:
            print(f"[PG KV SAVE WARN] {store_key}: {exc}")
    fallback_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_users() -> dict:
    return _kv_load("users", USERS_FILE)


def _save_users(data: dict) -> None:
    _kv_save("users", data, USERS_FILE)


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
    return _kv_load("keys", KEYS_FILE)


def _save_keys(data: dict) -> None:
    _kv_save("keys", data, KEYS_FILE)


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
    if _init_pg():
        try:
            conn = _pg_connect()
            try:
                with conn:
                    with conn.cursor() as cur:
                        raw = json.dumps(row, ensure_ascii=False)
                        if path == SIGNALS_FILE:
                            cur.execute(
                                "INSERT INTO autobot_signals (signal_id, ts_vn, payload) VALUES (%s, %s, %s::jsonb)",
                                (row.get("signal_id"), row.get("ts_vn"), raw),
                            )
                        elif path == OUTCOMES_FILE:
                            cur.execute(
                                "INSERT INTO autobot_outcomes (signal_id, hit_tp1, result, auto_flag, ts_vn, payload) VALUES (%s, %s, %s, %s, %s, %s::jsonb)",
                                (
                                    row.get("signal_id"),
                                    bool(row.get("hit_tp1")),
                                    row.get("result"),
                                    bool(row.get("auto", False)),
                                    row.get("ts_vn"),
                                    raw,
                                ),
                            )
                return
            finally:
                conn.close()
        except Exception as exc:
            print(f"[PG APPEND WARN] {path.name}: {exc}")
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict]:
    if _init_pg():
        try:
            conn = _pg_connect()
            try:
                with conn.cursor() as cur:
                    if path == SIGNALS_FILE:
                        cur.execute("SELECT payload FROM autobot_signals ORDER BY id ASC")
                    elif path == OUTCOMES_FILE:
                        cur.execute("SELECT payload FROM autobot_outcomes ORDER BY id ASC")
                    else:
                        return []
                    rows = []
                    for (val,) in cur.fetchall():
                        if isinstance(val, dict):
                            rows.append(val)
                        elif isinstance(val, str):
                            rows.append(json.loads(val))
                    return rows
            finally:
                conn.close()
        except Exception as exc:
            print(f"[PG LOAD WARN] {path.name}: {exc}")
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

    # Khung giờ VN (chỉ nhắc nhẹ ở 13:30–16:00, không bóp nghẹt sóng trend A+)
    if 13.5 <= hour_vn < 16.0:
        score -= 2.0
        reasons.append("Khung 13:30–16:00 VN (cẩn trọng biến động đầu phiên Âu) -2%")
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
        if ed is not None and ed >= 3.8:
            score -= 1.5
            reasons.append(f"Giá thật giãn khá xa EMA chậm (+{ed:.1f} ATR) -1.5%")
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
        if ed is not None and ed <= -3.8:
            score -= 1.5
            reasons.append(f"Giá thật giãn khá xa dưới EMA chậm ({ed:.1f} ATR) -1.5%")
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
    "Bạn là BULL AGENT (phe ủng hộ kèo) cho AUTOBOT PRIME — hệ thống MOMENTUM BREAKOUT đánh XAUUSD khung M2/M3/M6. "
    "Nhớ rằng trong breakout có ADX mạnh & DI áp đảo, RSI cực trị (SELL <30 / BUY >70) và giá cách EMA 2–3 ATR là ĐỘNG LƯỢNG MẠNH, không phải lý do yếu. "
    "Hãy tận dụng thêm 4 lớp bối cảnh nếu có trong JSON: `price_action_context` (sóng 30 nến + 10 nến cuối), "
    "`detected_patterns` (mô hình nến: Pinbar/Engulfing/Marubozu/Morning-Evening Star/Fakey/3 lính-quạ & mô hình giá: 2–3 đỉnh đáy, VĐV, Tam giác/Nêm, Break & Retest), "
    "`major_sr_levels` (thoáng cản trước TP1, `wall_before_tp1` rỗng), và `recent_memory`. "
    "Dựa strictly vào JSON, nêu TỐI ĐA 1 câu ngắn tiếng Việt (<= 22 từ) về điểm mạnh nhất giúp lệnh chạm TP1 trước SL."
)

PROMPT_BEAR = (
    "Bạn là BEAR AGENT (phe phản biện thực chiến) cho AUTOBOT PRIME — hệ thống MOMENTUM BREAKOUT đánh XAUUSD khung M2/M3/M6. "
    "KHÔNG phản biện máy móc 'RSI quá bán/quá mua', 'giá cách EMA 2–3 ATR', 'chuỗi HA dài' khi ADX>=25 và DI thuận hướng. "
    "Lưu ý: volume của OANDA:XAUUSD là tick volume nên 0.45–0.80 rất dễ bị méo sau 1 nến đột biến trước đó — CHỈ cảnh báo volume nếu < 0.35. "
    "Chỉ soi RỦI RO THẬT: ngược hẳn M15/H1 (-1 với BUY hoặc +1 với SELL), râu nến thật từ chối mạnh (>=0.45), sát cản<=0.35 ATR, "
    "cản lớn chắn trước TP1 (`major_sr_levels.wall_before_tp1` không rỗng — PDH/PDL/H1/mốc tròn $50), mô hình nến/giá ĐẢO CHIỀU ngược lệnh (`detected_patterns`: vd Pinbar/Engulfing/2 đỉnh-đáy/VĐV/Sao mai-hôm ngược chiều), "
    "quét thanh khoản ngược chiều hoặc cấu trúc 30 nến ngược hướng / kẹt giữa hộp (`price_action_context`), "
    "chuỗi SL gần đây (`recent_memory.consecutive_sl >= 2`), ATR giật bất thường (>2.4 hoặc <0.55), tin đỏ USD, hoặc giá thật đã trôi xa Entry (>=$3). "
    "Dựa strictly vào JSON, nêu TỐI ĐA 1 câu ngắn tiếng Việt (<= 22 từ)."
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
    if adx is not None and adx < 18.0:
        vetoes.append(f"LUẬT 3 — ADX quá yếu ({adx:.1f} < 18)")

    # 4. Cấm đuổi khi nến thật rút râu ngược chiều cực mạnh >= 60%
    if ev == "BUY":
        uw = sig.get("upper_wick_ratio")
        if uw is not None and uw >= 0.60:
            vetoes.append(f"LUẬT 4 — Nến thật rút râu trên mạnh ({uw*100:.0f}% >= 60%)")
    elif ev == "SELL":
        lw = sig.get("lower_wick_ratio")
        if lw is not None and lw >= 0.60:
            vetoes.append(f"LUẬT 4 — Nến thật rút râu dưới mạnh ({lw*100:.0f}% >= 60%)")

    # 5. Cấm mua đỉnh / bán đáy khi giá thật giãn cực đoan khỏi EMA chậm (>= 4.5 ATR)
    ed = sig.get("ema_dist_atr")
    if ed is not None:
        if ev == "BUY" and ed >= 4.5:
            vetoes.append(f"LUẬT 5 — Giá giãn cực đoan trên EMA chậm (+{ed:.2f} ATR >= 4.5)")
        elif ev == "SELL" and ed <= -4.5:
            vetoes.append(f"LUẬT 5 — Giá giãn cực đoan dưới EMA chậm ({ed:.2f} ATR <= -4.5)")

    # 6. Cấm đánh khi biến động bất thường (chợ chết hoặc giật bão)
    ar = sig.get("atr_ratio")
    if ar is not None:
        if ar < 0.50:
            vetoes.append(f"LUẬT 6 — Thị trường quá lặng (ATR {ar:.2f}x < 0.50)")
        elif ar > 2.80:
            vetoes.append(f"LUẬT 6 — Biến động giật bão bất thường (ATR {ar:.2f}x > 2.80)")

    # 7. Cấm đánh khi thanh khoản/volume quá cạn
    vr = sig.get("vol_ratio")
    if vr is not None and vr < 0.55:
        vetoes.append(f"LUẬT 7 — Volume quá cạn ({vr:.2f}x < 0.55)")

    # 8. CHỐT CHẶN CHỐNG TRÔI GIÁ HEIKIN ASHI (cân bằng cho vàng ~3,600)
    entry = sig.get("entry")
    real_c = sig.get("real_close")
    tp1 = sig.get("tp1")
    atr = sig.get("atr")
    if side != 0 and entry is not None and real_c is not None:
        slip = (float(real_c) - float(entry)) * side
        tp1_dist = abs(float(tp1) - float(entry)) if tp1 is not None else 0.0
        if slip >= 3.0:
            vetoes.append(f"LUẬT 8 — ĐÃ TRÔI GIÁ (+${slip:.2f} vượt $3.00 khỏi Entry) — CẤM ĐU")
        elif tp1_dist > 0 and slip >= 0.55 * tp1_dist:
            vetoes.append(f"LUẬT 8 — Giá đã chạy mất {(slip / tp1_dist) * 100:.0f}% quãng đường TP1 — CẤM ĐU")
        elif atr is not None and tp1_dist > 0 and tp1_dist < 0.65 * float(atr):
            vetoes.append(f"LUẬT 8 — TP1 (${tp1_dist:.2f}) quá hẹp so với ATR (${float(atr):.2f}) — dễ trôi/quét")

    return vetoes


PROMPT_CHECKER = (
    "Bạn là CROSS-EXAM CHECKER (Kiểm toán viên phản biện chéo) cho bàn trade XAUUSD AUTOBOT PRIME (Momentum Breakout M2/M3/M5/M6, TP1 +$5 / SL -$10).\n"
    "Đọc `market_data`, `bull_case`, `bear_case`, `regular_candle_view`, `heikin_ashi_view` để BẮT LỖI LẬP LUẬN:\n"
    "1) Nếu Bear chê máy móc 'RSI quá bán/mua', 'giá cách EMA 2–3 ATR', 'chuỗi HA dài' hoặc 'volume 0.45–0.80' (do tick OANDA) khi ADX>=23 & DI thuận -> bác bỏ rõ.\n"
    "2) Nếu Bull/HA quên mất rủi ro THẬT: `wall_before_tp1`, mô hình đảo chiều ngược lệnh, `liquidity_sweep` ngược hướng, `exness_live.slip_vs_tv_entry_usd` lớn (>=$1.5), spread giãn, phiên xấu (giao ngày), ngược M15/H1, hoặc tin đỏ USD -> chỉ mặt ngay!\n"
    "3) Chấm `trap_risk`: LOW | MEDIUM | HIGH.\n"
    "BẮT BUỘC trả về đúng JSON (không markdown):\n"
    '{"trap_risk": "LOW", "critique": "1 câu sắc bén tiếng Việt (<= 26 từ) chỉ ra bên nào đang lập luận đúng hơn và điểm mù lớn nhất"}'
)

PROMPT_JUDGE = (
    "Bạn là RISK JUDGE (Trọng tài định lượng) cho AUTOBOT PRIME — hệ thống MOMENTUM BREAKOUT đánh XAUUSD khung M2/M3/M5/M6 (TP1 thường +$5, SL -$10).\n"
    "HIỂU ĐÚNG BẢN CHẤT BREAKOUT:\n"
    "- Đánh THEO ĐÀ PHÁ VỠ: khi ADX>=23 và DI thuận hướng rõ, RSI cực trị, |ema_dist_atr| 2.0–3.8 và chuỗi HA dài (6–15 nến râu ngược nhỏ) là ĐỘNG LƯỢNG THẬT — KHÔNG hạ điểm vì 'RSI quá bán/mua', 'sóng già' hay 'đuổi giá'!\n"
    "- mtf_15m = 0 / mtf_60m = 0 là TRUNG TÍNH; volume OANDA 0.45–0.80 là bình thường (CHỈ phạt nếu < 0.35).\n"
    "- Tham khảo phản biện chéo `checker_audit` (`trap_risk` + `critique`), `price_action_context` (sóng 30 nến + 10 nến cuối), `detected_patterns` (mẫu nến & mô hình giá), `major_sr_levels` (`wall_before_tp1`), `session_context`, `exness_live` (giá/spread/6-TF Exness nếu có), và `recent_memory`.\n"
    "CHẤM ĐIỂM MINH BẠCH THEO 5 TRỤ CỘT (số nguyên, Python sẽ tự cộng tổng thành win_pct):\n"
    "1) `momentum` (0..25): sạch & ADX>=25 & DI áp đảo -> 19..23; vừa -> 14..18; yếu (<20) -> 6..12.\n"
    "2) `structure_pa` (0..25): thuận HH/HL|LH/LL, breakout/retest/mô hình thuận -> 19..23; trung tính -> 14..17; sweep ngược/mô hình đảo chiều/kẹt hộp -> 4..11.\n"
    "3) `levels_room` (0..20): thoáng cản trước TP1 -> 15..19; cản sát nhưng động lượng rất mạnh -> 10..13; có `wall_before_tp1` rõ -> 3..8.\n"
    "4) `mtf_session` (0..15): đồng thuận M15/H1 (hoặc Exness 6-TF) + phiên đẹp (Âu/Mỹ Overlap) -> 12..14; trung tính -> 9..11; ngược M15/H1 hoặc tin đỏ USD/phiên giao ngày -> 2..6.\n"
    "5) `execution_risk` (0..15): nến thật sạch, râu ngược nhỏ, không trượt giá/giãn spread -> 11..14; có rủi ro nhẹ/SL liên tiếp>=2 -> 7..10; râu>=0.45 hoặc trượt>=$2.5 -> 2..6.\n"
    "(Mốc chuẩn: kèo breakout sạch đạt ~76–83; kèo lửng lơ ~68–73; kèo bẫy/ngược cản ~25–55. Ngưỡng: >=74 VÀO LỆNH, 68–73 CÂN NHẮC, <68 BỎ QUA.)\n"
    "BẮT BUỘC trả về đúng JSON (không markdown, không giải thích thừa):\n"
    '{"rubric":{"momentum":20,"structure_pa":19,"levels_room":16,"mtf_session":12,"execution_risk":11},"execution_plan":"1 cụm ngắn thực chiến","invalidate_if":"điều kiện hủy kèo ngắn gọn","reason":"1 câu kết luận sắc bén tiếng Việt cân bằng Bull, Bear và Checker"}'
)


def _discover_available_models() -> list[str]:
    """Lấy danh sách model khả dụng từ GET /models (cache 5 phút) để tự đổi khi model lỗi."""
    now_ts = time.time()
    if now_ts - _MODELS_CACHE["ts"] < 300 and _MODELS_CACHE["models"]:
        return list(_MODELS_CACHE["models"])
    try:
        resp = requests.get(
            f"{AI_BASE_URL}/models",
            headers={"Authorization": f"Bearer {AI_API_KEY}"},
            timeout=6,
        )
        if resp.ok:
            ids = [str(m.get("id", "")).strip() for m in resp.json().get("data", []) if m.get("id")]
            if ids:
                _MODELS_CACHE["ts"] = now_ts
                _MODELS_CACHE["models"] = ids
                return ids
    except Exception as exc:
        print(f"[AI MODELS DISCOVERY WARN] {exc}")
    _MODELS_CACHE["ts"] = now_ts
    return []


def _call_llm(system_prompt: str, user_content: str, timeout: int = 18) -> Optional[str]:
    """Gọi LLM với cơ chế tự động đổi sang model dự phòng nếu model hiện tại lỗi / 503 / 404 / 429."""
    global _ACTIVE_AI_MODEL
    first = _ACTIVE_AI_MODEL or AI_MODEL
    tried: list[str] = []
    candidates: list[str] = [first]
    last_err = ""

    def _try_one(model_id: str) -> Optional[str]:
        nonlocal last_err
        try:
            resp = requests.post(
                f"{AI_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {AI_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_id,
                    "temperature": 0.2,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                },
                timeout=timeout,
            )
            if not resp.ok:
                last_err = f"HTTP {resp.status_code}"
                print(f"[AI API ERROR] model={model_id} {resp.status_code}: {resp.text[:200]}")
                return None
            txt = resp.json()["choices"][0]["message"]["content"].strip()
            return txt if txt else None
        except Exception as exc:
            last_err = type(exc).__name__
            print(f"[AI API EXCEPTION] model={model_id} {exc}")
            return None

    res = _try_one(first)
    if res is not None:
        return res
    tried.append(first)

    extras = list(AI_FALLBACK_MODELS) + [AI_MODEL] + _discover_available_models()
    for m in extras:
        if m and m not in tried and m not in candidates:
            candidates.append(m)

    for alt in candidates[1:]:
        tried.append(alt)
        res = _try_one(alt)
        if res is not None:
            old_m = _ACTIVE_AI_MODEL
            _ACTIVE_AI_MODEL = alt
            print(f"[AI FAILOVER] Switched active model: {old_m} -> {alt} (reason: {last_err})")
            pair = f"{old_m}->{alt}"
            if _LAST_FAILOVER_NOTICE["pair"] != pair or (time.time() - _LAST_FAILOVER_NOTICE["ts"] > 1800):
                _LAST_FAILOVER_NOTICE["pair"] = pair
                _LAST_FAILOVER_NOTICE["ts"] = time.time()
                send_telegram(
                    f"🔄 <b>TỰ ĐỔI MODEL AI</b>\n"
                    f"Model cũ <code>{old_m}</code> lỗi ({last_err}).\n"
                    f"Đã tự chuyển sang: <code>{alt}</code> ✅"
                )
            return res

    return None


PROMPT_REG_VIEW = (
    "Bạn là chuyên gia phân tích NẾN THƯỜNG (price action giá thật) cho AUTOBOT PRIME (Momentum Breakout XAUUSD M2/M3/M6, TP1 +$5 / SL -$10).\n"
    "CHỈ dựa trên dữ liệu nến THƯỜNG (real_close, body_ratio, upper_wick_ratio, lower_wick_ratio, atr_ratio, vol_ratio, ema_dist_atr, dist_res_atr, dist_sup_atr, ema_slope, mtf_15m, mtf_60m, usd_high_news, price_action_context, detected_patterns, major_sr_levels).\n"
    "Lưu ý: ADX>=23 + DI thuận hướng thì không sợ RSI cực trị hay cách EMA 2–3.5 ATR; mtf=0 là trung tính; volume OANDA là tick volume (chỉ phạt nếu vol_ratio < 0.35, không phạt 0.45–0.80). "
    "Chú ý thêm bối cảnh 30 nến + 10 nến cuối (`price_action_context`), các mô hình nến/giá đã nhận diện (`detected_patterns`: Pinbar/Engulfing/Fakey/Morning-Evening Star/2-3 đỉnh đáy/VĐV/Tam giác/Nêm/Break&Retest), và tường cản lớn trước TP1 (`major_sr_levels.wall_before_tp1`). "
    "Phạt nặng nếu ngược hẳn M15/H1, râu thật từ chối >=0.45, sát cản<=0.35 ATR, cản lớn chắn trước TP1 khi xung lực thường, quét thanh khoản ngược chiều, trôi giá >= $3, tin đỏ USD.\n"
    "BẮT BUỘC trả về đúng JSON (không markdown):\n"
    '{"win_pct": 75.0, "reason": "1 câu phân tích ngắn tiếng Việt (<= 22 từ) thuần góc nhìn NẾN THƯỜNG"}'
)

PROMPT_HA_VIEW = (
    "Bạn là chuyên gia phân tích NẾN HEIKIN ASHI (động lượng mượt HA) cho AUTOBOT PRIME (Momentum Breakout XAUUSD M2/M3/M6, TP1 +$5 / SL -$10).\n"
    "CHỈ dựa trên dữ liệu HEIKIN ASHI (entry, ha_body_ratio, ha_upper_wick_ratio, ha_lower_wick_ratio, ha_streak, adx, di_p, di_m, rsi, usd_high_news).\n"
    "Cách đọc HA ĐÚNG CHO BREAKOUT: thân HA chắc + râu ngược chiều ngắn (<0.20) + ADX>=23 + DI thuận hướng = XU HƯỚNG MƯỢT BỀN VỮNG (kể cả ha_streak 6–15 nến và RSI cực trị — TUYỆT ĐỐI KHÔNG tự hạ điểm vì 'sóng già' hay 'RSI gần quá bán/mua'!); CHỈ trừ điểm khi râu HA ngược chiều dài (>=0.30), thân HA teo nhỏ (<0.30), ADX yếu (<20), DI không thuận hướng, hoặc có tin đỏ USD.\n"
    "BẮT BUỘC trả về đúng JSON (không markdown):\n"
    '{"win_pct": 78.0, "reason": "1 câu phân tích ngắn tiếng Việt (<= 22 từ) thuần góc nhìn NẾN HA"}'
)


def _parse_view_json(raw: Optional[str]) -> Optional[dict]:
    if not raw:
        return None
    try:
        txt = raw.strip()
        if txt.startswith("```"):
            txt = txt.strip("`").replace("json\n", "", 1).strip()
        obj = json.loads(txt)
        return {
            "win_pct": max(5.0, min(95.0, round(float(obj["win_pct"]), 1))),
            "reason": str(obj.get("reason", "")).strip(),
        }
    except Exception:
        return None


def _parse_recent_bars_context(recent_bars: Optional[str], event: str, atr: Optional[float]) -> Optional[dict]:
    """Phân tích bối cảnh Price Action 2 tầng từ tối đa 30 nến thật gần nhất (sóng 30 nến + nhịp 10 nến cuối)."""
    if not recent_bars:
        return None
    all_bars = []
    for chunk in str(recent_bars).split(";"):
        parts = chunk.strip().split(",")
        if len(parts) != 4:
            continue
        try:
            o, h, l, c = (float(p) for p in parts)
            if h >= l and o > 0 and c > 0:
                all_bars.append((o, h, l, c))
        except Exception:
            continue
    if len(all_bars) < 4:
        return None
    all_bars = all_bars[-30:]
    bars = all_bars[-10:]
    seq = "".join("U" if c >= o else "D" for o, h, l, c in bars)
    ranges = [max(h - l, 0.01) for o, h, l, c in bars]
    avg_rng = sum(ranges) / len(ranges)
    early_rng = sum(ranges[:-3]) / max(len(ranges[:-3]), 1)
    late_rng = sum(ranges[-3:]) / 3.0
    compression = round(late_rng / max(early_rng, 0.01), 2)

    def _classify_structure(seg: list[tuple[float, float, float, float]]) -> str:
        mid_i = len(seg) // 2
        hi1 = max(b[1] for b in seg[:mid_i])
        lo1 = min(b[2] for b in seg[:mid_i])
        hi2 = max(b[1] for b in seg[mid_i:])
        lo2 = min(b[2] for b in seg[mid_i:])
        if hi2 > hi1 and lo2 > lo1:
            return "HH/HL (tăng)"
        if hi2 < hi1 and lo2 < lo1:
            return "LH/LL (giảm)"
        if hi2 > hi1 and lo2 < lo1:
            return "Mở rộng / quét 2 đầu"
        if hi2 >= hi1 and lo2 > lo1:
            return "Nghiêng tăng (HL)"
        if hi2 <= hi1 and lo2 < lo1:
            return "Nghiêng giảm (LL)"
        if hi2 > hi1 and lo2 >= lo1:
            return "Nghiêng tăng (HH)"
        if hi2 < hi1 and lo2 <= lo1:
            return "Nghiêng giảm (LH)"
        return "Nén biên độ (tích lũy)"

    structure = _classify_structure(bars)

    # Phát hiện quét thanh khoản ở 3 nến cuối so với vùng trước đó
    lookback_hi_lo = all_bars[:-3] if len(all_bars) >= 8 else bars[:-3]
    prev_hi = max(b[1] for b in lookback_hi_lo)
    prev_lo = min(b[2] for b in lookback_hi_lo)
    last_hi = max(b[1] for b in bars[-3:])
    last_lo = min(b[2] for b in bars[-3:])
    last_c = bars[-1][3]
    sweep = "none"
    if last_hi > prev_hi and last_c < prev_hi:
        sweep = "Quét đỉnh (liquidity sweep up)"
    elif last_lo < prev_lo and last_c > prev_lo:
        sweep = "Quét đáy (liquidity sweep down)"

    atr_safe = max(float(atr or avg_rng or 1.0), 0.1)
    net_move_atr = round((bars[-1][3] - bars[0][0]) / atr_safe, 2)

    # Tầng bối cảnh lớn (khi gửi >= 12 nến, tối ưu cho 30 nến)
    macro_info = None
    macro_summary = ""
    if len(all_bars) >= 12:
        sw_hi = max(b[1] for b in all_bars)
        sw_lo = min(b[2] for b in all_bars)
        sw_rng = max(sw_hi - sw_lo, 0.01)
        pos_pct = round((last_c - sw_lo) / sw_rng * 100.0, 1)
        bull_cnt = sum(1 for o, h, l, c in all_bars if c >= o)
        bear_cnt = len(all_bars) - bull_cnt
        macro_struct = _classify_structure(all_bars)
        net_move_macro = round((last_c - all_bars[0][0]) / atr_safe, 2)
        prior_bars = all_bars[:-1]
        prior_hi = max(b[1] for b in prior_bars)
        prior_lo = min(b[2] for b in prior_bars)
        if last_c > prior_hi:
            brk_status = f"Breakout PHÁ ĐỈNH {len(prior_bars)} nến ({prior_hi:.2f})"
        elif last_c < prior_lo:
            brk_status = f"Breakout PHÁ ĐÁY {len(prior_bars)} nến ({prior_lo:.2f})"
        elif pos_pct >= 80:
            brk_status = "Áp sát đỉnh hộp"
        elif pos_pct <= 20:
            brk_status = "Áp sát đáy hộp"
        else:
            brk_status = "Trong hộp biên độ"
        macro_info = {
            "total_bars": len(all_bars),
            "structure": macro_struct,
            "swing_high": round(sw_hi, 2),
            "swing_low": round(sw_lo, 2),
            "range_atr": round(sw_rng / atr_safe, 2),
            "range_pos_pct": pos_pct,
            "bull_vs_bear": f"{bull_cnt}U/{bear_cnt}D",
            "net_move_atr": net_move_macro,
            "breakout_status": brk_status,
        }
        macro_summary = (
            f"Sóng {len(all_bars)} nến: {macro_struct}, pos={pos_pct:.0f}% hộp "
            f"[{sw_lo:.1f}–{sw_hi:.1f}], {bull_cnt}U/{bear_cnt}D, {net_move_macro:+.2f} ATR ({brk_status}) | "
        )

    return {
        "bars_count": len(all_bars),
        "macro_30": macro_info,
        "dir_seq": seq,
        "structure": structure,
        "net_move_atr": net_move_atr,
        "late_vs_early_rng": compression,
        "liquidity_sweep": sweep,
        "ohlc_10bars": ";".join(f"{o:.2f},{h:.2f},{l:.2f},{c:.2f}" for o, h, l, c in bars),
        "summary": (
            f"{macro_summary}"
            f"{len(bars)} nến cuối [{seq}], {structure}, dịch chuyển {net_move_atr:+.2f} ATR, nén={compression:.2f}x, sweep={sweep}"
        ),
    }


def _compute_major_levels_context(sig: dict) -> dict:
    """Tính khoảng cách tới cản lớn (PDH/PDL, H1 Res/Sup, mốc tròn $50/$100) và cảnh báo tường chắn trước TP1."""
    px = float(sig.get("real_close") or sig.get("entry") or 0.0)
    ev = str(sig.get("event", "")).upper()
    tp1 = float(sig["tp1"]) if sig.get("tp1") is not None else None
    atr = max(float(sig.get("atr") or 3.0), 0.5)
    levels: dict[str, float] = {}
    for k in ("pdh", "pdl", "h1_res", "h1_sup"):
        v = sig.get(k)
        if v is not None and float(v) > 0:
            levels[k.upper()] = round(float(v), 2)
    if px > 0:
        r_down = int(px // 50) * 50
        r_up = r_down + 50
        levels[f"ROUND_{r_up}"] = float(r_up)
        levels[f"ROUND_{r_down}"] = float(r_down)

    ahead = []
    blocking_tp1 = []
    for name, lv in levels.items():
        diff = lv - px
        if ev == "BUY" and diff >= -0.3:
            ahead.append((diff, name, lv))
            if tp1 is not None and px < lv <= tp1:
                blocking_tp1.append(f"{name} ({lv:.1f})")
        elif ev == "SELL" and diff <= 0.3:
            ahead.append((-diff, name, lv))
            if tp1 is not None and tp1 <= lv < px:
                blocking_tp1.append(f"{name} ({lv:.1f})")
    ahead.sort(key=lambda x: x[0])
    nearest_ahead = [
        {"level": name, "price": lv, "dist_usd": round(d, 2), "dist_atr": round(d / atr, 2)}
        for d, name, lv in ahead[:3]
    ]
    wall_txt = ", ".join(blocking_tp1) if blocking_tp1 else "Không có cản lớn chắn trước TP1"
    return {
        "levels": levels,
        "nearest_ahead": nearest_ahead,
        "wall_before_tp1": blocking_tp1,
        "summary": (
            f"Cản chắn trước TP1: {wall_txt}"
            + (f" | Gần nhất: {nearest_ahead[0]['level']} {nearest_ahead[0]['price']} ({nearest_ahead[0]['dist_atr']:.2f} ATR)" if nearest_ahead else "")
        ),
    }


def _build_recent_memory(max_n: int = 5) -> dict:
    """Trí nhớ ngắn hạn từ 5 kèo gần nhất + tự rút kinh nghiệm từ outcomes thật."""
    sigs = _load_jsonl(SIGNALS_FILE)
    outs = {o["signal_id"]: ("TP1" if o.get("hit_tp1") else "SL") for o in _load_jsonl(OUTCOMES_FILE)}
    recent = []
    for s in sigs[-max_n:]:
        sid = s.get("signal_id", "")
        recent.append({
            "time": str(s.get("ts_vn", ""))[-8:],
            "dir": f"{s.get('event')} M{s.get('timeframe')}",
            "ai": f"{s.get('decision')} ({s.get('score')}%)",
            "result": outs.get(sid, "PENDING"),
        })
    # Tính chuỗi SL gần nhất trong các lệnh đã có kết quả
    closed_pairs = [(s, outs[s["signal_id"]]) for s in sigs if s.get("signal_id") in outs]
    sl_streak = 0
    for _, res in reversed(closed_pairs):
        if res == "SL":
            sl_streak += 1
        else:
            break
    reflection = "Chưa đủ mẫu kết quả thật (cần >= 6 lệnh gắn nhãn TP1/SL)."
    if len(closed_pairs) >= 6:
        tp_scores = [float(s.get("score") or 0) for s, r in closed_pairs if r == "TP1"]
        sl_scores = [float(s.get("score") or 0) for s, r in closed_pairs if r == "SL"]
        tp_avg = round(sum(tp_scores) / len(tp_scores), 1) if tp_scores else 0.0
        sl_avg = round(sum(sl_scores) / len(sl_scores), 1) if sl_scores else 0.0
        wr = round(len(tp_scores) * 100.0 / len(closed_pairs), 1)
        reflection = f"{len(closed_pairs)} lệnh thật: WR TP1={wr}% | điểm TB TP1={tp_avg}% vs SL={sl_avg}%."
    return {
        "recent_5": recent,
        "consecutive_sl": sl_streak,
        "total_labeled": len(closed_pairs),
        "reflection": reflection,
        "summary": f"SL liên tiếp={sl_streak} | {reflection}",
    }


def _detect_candlestick_and_chart_patterns(recent_bars: Optional[str], event: str, atr: Optional[float]) -> Optional[dict]:
    """Bộ nhận diện toàn diện mẫu nến (1–3 nến) & mô hình giá (trên 30 nến thật) bằng toán học OHLC chính xác."""
    if not recent_bars:
        return None
    all_bars: list[tuple[float, float, float, float]] = []
    for chunk in str(recent_bars).split(";"):
        parts = chunk.strip().split(",")
        if len(parts) != 4:
            continue
        try:
            o, h, l, c = (float(p) for p in parts)
            if h >= l and o > 0 and c > 0:
                all_bars.append((o, h, l, c))
        except Exception:
            continue
    if len(all_bars) < 3:
        return None
    all_bars = all_bars[-30:]
    atr_val = max(float(atr or (sum(max(b[1] - b[2], 0.01) for b in all_bars[-10:]) / min(len(all_bars), 10)) or 1.0), 0.1)

    def _m(b: tuple[float, float, float, float]) -> dict:
        o, h, l, c = b
        rng = max(h - l, 1e-6)
        body = abs(c - o)
        up = h - max(o, c)
        dn = min(o, c) - l
        return {
            "o": o, "h": h, "l": l, "c": c,
            "rng": rng, "body": body,
            "br": body / rng, "ur": up / rng, "dr": dn / rng,
            "bull": c > o, "bear": c < o,
            "mid": (o + c) / 2.0,
        }

    candle_pats: list[dict] = []
    chart_pats: list[dict] = []

    def _add_cp(name: str, bias: str, note: str = "") -> None:
        candle_pats.append({"name": name, "bias": bias, "note": note})

    def _add_ch(name: str, bias: str, note: str = "") -> None:
        chart_pats.append({"name": name, "bias": bias, "note": note})

    c0 = _m(all_bars[-1])
    c1 = _m(all_bars[-2])
    c2 = _m(all_bars[-3])
    # Ngữ cảnh ngắn trước nến cuối để phân biệt Búa/Treo cổ/Sao băng chính xác hơn
    prior_trend_up = all_bars[-2][3] > all_bars[max(0, len(all_bars) - 6)][0]
    prior_trend_dn = all_bars[-2][3] < all_bars[max(0, len(all_bars) - 6)][0]

    # --- A. MẪU 1 NẾN (trên nến đóng gần nhất) ---
    if c0["rng"] >= 0.35 * atr_val:
        if c0["br"] >= 0.78 and c0["ur"] <= 0.12 and c0["dr"] <= 0.12:
            if c0["bull"]:
                _add_cp("Marubozu tăng", "BULL", "lực mua áp đảo suốt nến")
            elif c0["bear"]:
                _add_cp("Marubozu giảm", "BEAR", "lực bán áp đảo suốt nến")
        if c0["dr"] >= 0.58 and c0["br"] <= 0.30 and c0["ur"] <= 0.20:
            if c0["br"] <= 0.12:
                _add_cp("Dragonfly Doji", "BULL", "từ chối giá thấp cực mạnh")
            else:
                _add_cp("Pinbar tăng / Hammer (Búa)" if not prior_trend_up else "Pinbar rút chân dưới", "BULL", "rút chân dưới mạnh")
        if c0["ur"] >= 0.58 and c0["br"] <= 0.30 and c0["dr"] <= 0.20:
            if c0["br"] <= 0.12:
                _add_cp("Gravestone Doji", "BEAR", "từ chối giá cao cực mạnh")
            else:
                _add_cp("Pinbar giảm / Shooting Star" if prior_trend_up else "Pinbar rút râu trên", "BEAR", "từ chối giá cao mạnh")
        if c0["br"] <= 0.12 and c0["dr"] < 0.58 and c0["ur"] < 0.58:
            _add_cp("Doji lưỡng lự", "NEUTRAL", "phe mua/bán cân bằng")
        elif c0["br"] <= 0.30 and c0["ur"] >= 0.25 and c0["dr"] >= 0.25:
            _add_cp("Spinning Top (Con xoay)", "NEUTRAL", "lưỡng lự biên độ vừa")

    # --- B. MẪU 2 NẾN ---
    if c1["bear"] and c0["bull"] and c0["o"] <= c1["c"] + 0.05 * atr_val and c0["c"] >= c1["o"] and c0["body"] > c1["body"] * 1.05:
        _add_cp("Bullish Engulfing (Nhấn chìm tăng)", "BULL", "nuốt trọn nến giảm trước")
    if c1["bull"] and c0["bear"] and c0["o"] >= c1["c"] - 0.05 * atr_val and c0["c"] <= c1["o"] and c0["body"] > c1["body"] * 1.05:
        _add_cp("Bearish Engulfing (Nhấn chìm giảm)", "BEAR", "nuốt trọn nến tăng trước")
    if c0["h"] <= c1["h"] and c0["l"] >= c1["l"]:
        _add_cp("Inside Bar", "NEUTRAL", "nến nén chờ breakout")
    if c1["bear"] and c0["bull"] and c1["br"] >= 0.45 and c0["c"] > c1["mid"] and c0["c"] < c1["o"] and c0["o"] <= c1["c"] + 0.06 * atr_val:
        _add_cp("Piercing Line (Xuyên thấu tăng)", "BULL", "đóng vượt 50% thân nến giảm")
    if c1["bull"] and c0["bear"] and c1["br"] >= 0.45 and c0["c"] < c1["mid"] and c0["c"] > c1["o"] and c0["o"] >= c1["c"] - 0.06 * atr_val:
        _add_cp("Dark Cloud Cover (Mây đen)", "BEAR", "đóng thủng 50% thân nến tăng")
    if c1["bull"] and c0["bear"] and abs(c1["h"] - c0["h"]) <= 0.12 * atr_val and c1["ur"] >= 0.18 and c0["ur"] >= 0.18:
        _add_cp("Tweezer Top (Đỉnh nhíp)", "BEAR", "2 nến từ chối cùng đỉnh")
    if c1["bear"] and c0["bull"] and abs(c1["l"] - c0["l"]) <= 0.12 * atr_val and c1["dr"] >= 0.18 and c0["dr"] >= 0.18:
        _add_cp("Tweezer Bottom (Đáy nhíp)", "BULL", "2 nến từ chối cùng đáy")

    # --- C. MẪU 3 NẾN ---
    if c2["bear"] and c2["br"] >= 0.45 and c1["br"] <= 0.35 and c0["bull"] and c0["c"] >= c2["mid"]:
        _add_cp("Morning Star (Sao mai tăng)", "BULL", "bộ 3 nến đảo chiều tăng")
    if c2["bull"] and c2["br"] >= 0.45 and c1["br"] <= 0.35 and c0["bear"] and c0["c"] <= c2["mid"]:
        _add_cp("Evening Star (Sao hôm giảm)", "BEAR", "bộ 3 nến đảo chiều giảm")
    if c2["bull"] and c1["bull"] and c0["bull"] and c1["c"] > c2["c"] and c0["c"] > c1["c"] and min(c2["br"], c1["br"], c0["br"]) >= 0.50:
        _add_cp("Three White Soldiers (3 lính trắng)", "BULL", "đà tăng 3 nến thân chắc")
    if c2["bear"] and c1["bear"] and c0["bear"] and c1["c"] < c2["c"] and c0["c"] < c1["c"] and min(c2["br"], c1["br"], c0["br"]) >= 0.50:
        _add_cp("Three Black Crows (3 quạ đen)", "BEAR", "đà giảm 3 nến thân chắc")
    # Inside Bar tại c1 rồi c0 phá giả (Fakey)
    c1_inside_c2 = c1["h"] <= c2["h"] and c1["l"] >= c2["l"]
    if c1_inside_c2:
        if c0["l"] < c2["l"] and c0["c"] > c2["l"] and c0["bull"]:
            _add_cp("Fakey tăng (False Breakdown)", "BULL", "phá giả đáy Inside Bar rồi rút lên")
        elif c0["h"] > c2["h"] and c0["c"] < c2["h"] and c0["bear"]:
            _add_cp("Fakey giảm (False Breakout)", "BEAR", "phá giả đỉnh Inside Bar rồi đạp xuống")
        if c2["bear"] and c1["bull"] and c0["bull"] and c0["c"] > c2["o"]:
            _add_cp("Three Inside Up", "BULL", "xác nhận đảo chiều tăng")
        if c2["bull"] and c1["bear"] and c0["bear"] and c0["c"] < c2["o"]:
            _add_cp("Three Inside Down", "BEAR", "xác nhận đảo chiều giảm")

    # --- D. MÔ HÌNH GIÁ TRÊN CỬA SỔ TỐI ĐA 30 NẾN ---
    n = len(all_bars)
    if n >= 12:
        piv_hi: list[tuple[int, float]] = []
        piv_lo: list[tuple[int, float]] = []
        for i in range(2, n - 2):
            hi_i = all_bars[i][1]
            lo_i = all_bars[i][2]
            if hi_i >= all_bars[i - 1][1] and hi_i >= all_bars[i - 2][1] and hi_i >= all_bars[i + 1][1] and hi_i >= all_bars[i + 2][1]:
                piv_hi.append((i, hi_i))
            if lo_i <= all_bars[i - 1][2] and lo_i <= all_bars[i - 2][2] and lo_i <= all_bars[i + 1][2] and lo_i <= all_bars[i + 2][2]:
                piv_lo.append((i, lo_i))

        def _dedup_pivots(pts: list[tuple[int, float]], is_high: bool) -> list[tuple[int, float]]:
            out: list[tuple[int, float]] = []
            for idx, val in pts:
                if out and idx - out[-1][0] <= 2:
                    if (is_high and val >= out[-1][1]) or (not is_high and val <= out[-1][1]):
                        out[-1] = (idx, val)
                else:
                    out.append((idx, val))
            return out

        piv_hi = _dedup_pivots(piv_hi, True)
        piv_lo = _dedup_pivots(piv_lo, False)
        last_c = all_bars[-1][3]

        # 2 đỉnh / 3 đỉnh (Double / Triple Top)
        if len(piv_hi) >= 2:
            i1, h1 = piv_hi[-2]
            i2, h2 = piv_hi[-1]
            if i2 - i1 >= 4 and abs(h1 - h2) <= 0.45 * atr_val:
                neck = min(b[2] for b in all_bars[i1:i2 + 1])
                broken = last_c < neck
                if len(piv_hi) >= 3 and (piv_hi[-2][0] - piv_hi[-3][0] >= 3) and abs(piv_hi[-3][1] - (h1 + h2) / 2) <= 0.55 * atr_val:
                    _add_ch("3 đỉnh (Triple Top)", "BEAR", f"vùng {h2:.1f}, neckline {neck:.1f}" + (" [ĐÃ PHÁ]" if broken else " [chưa phá]"))
                else:
                    _add_ch("2 đỉnh (Double Top)", "BEAR", f"{h1:.1f}/{h2:.1f}, neckline {neck:.1f}" + (" [ĐÃ PHÁ]" if broken else " [chưa phá]"))

        # 2 đáy / 3 đáy (Double / Triple Bottom)
        if len(piv_lo) >= 2:
            i1, l1 = piv_lo[-2]
            i2, l2 = piv_lo[-1]
            if i2 - i1 >= 4 and abs(l1 - l2) <= 0.45 * atr_val:
                neck = max(b[1] for b in all_bars[i1:i2 + 1])
                broken = last_c > neck
                if len(piv_lo) >= 3 and (piv_lo[-2][0] - piv_lo[-3][0] >= 3) and abs(piv_lo[-3][1] - (l1 + l2) / 2) <= 0.55 * atr_val:
                    _add_ch("3 đáy (Triple Bottom)", "BULL", f"vùng {l2:.1f}, neckline {neck:.1f}" + (" [ĐÃ PHÁ]" if broken else " [chưa phá]"))
                else:
                    _add_ch("2 đáy (Double Bottom)", "BULL", f"{l1:.1f}/{l2:.1f}, neckline {neck:.1f}" + (" [ĐÃ PHÁ]" if broken else " [chưa phá]"))

        # Vai–Đầu–Vai / VĐV ngược
        if len(piv_hi) >= 3:
            (i1, ls), (i2, hd), (i3, rs) = piv_hi[-3:]
            if hd > ls + 0.35 * atr_val and hd > rs + 0.35 * atr_val and abs(ls - rs) <= 0.65 * atr_val and i3 - i1 >= 8:
                nl1 = min(b[2] for b in all_bars[i1:i2 + 1])
                nl2 = min(b[2] for b in all_bars[i2:i3 + 1])
                neck = (nl1 + nl2) / 2.0
                _add_ch("Vai–Đầu–Vai (H&S)", "BEAR", f"đầu {hd:.1f}, neckline {neck:.1f}" + (" [ĐÃ PHÁ]" if last_c < neck else " [chưa phá]"))
        if len(piv_lo) >= 3:
            (i1, ls), (i2, hd), (i3, rs) = piv_lo[-3:]
            if hd < ls - 0.35 * atr_val and hd < rs - 0.35 * atr_val and abs(ls - rs) <= 0.65 * atr_val and i3 - i1 >= 8:
                nl1 = max(b[1] for b in all_bars[i1:i2 + 1])
                nl2 = max(b[1] for b in all_bars[i2:i3 + 1])
                neck = (nl1 + nl2) / 2.0
                _add_ch("Vai–Đầu–Vai ngược (Inv H&S)", "BULL", f"đầu {hd:.1f}, neckline {neck:.1f}" + (" [ĐÃ PHÁ]" if last_c > neck else " [chưa phá]"))

        # Tam giác / Nêm nén / Kênh giá bằng hồi quy tuyến tính trên pivot (hoặc 3 đoạn)
        def _lin_slope(pts: list[tuple[int, float]]) -> Optional[float]:
            if len(pts) < 2:
                return None
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            mx = sum(xs) / len(xs)
            my = sum(ys) / len(ys)
            denom = sum((x - mx) ** 2 for x in xs)
            if denom < 1e-6:
                return None
            return (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom) / atr_val

        sh = _lin_slope(piv_hi[-4:]) if len(piv_hi) >= 2 else None
        sl = _lin_slope(piv_lo[-4:]) if len(piv_lo) >= 2 else None
        if sh is not None and sl is not None:
            if abs(sh) <= 0.06 and sl >= 0.08:
                _add_ch("Tam giác tăng (Ascending Triangle)", "BULL", f"đỉnh phẳng, đáy dốc +{sl:.2f} ATR/nến")
            elif abs(sl) <= 0.06 and sh <= -0.08:
                _add_ch("Tam giác giảm (Descending Triangle)", "BEAR", f"đáy phẳng, đỉnh dốc {sh:.2f} ATR/nến")
            elif sh <= -0.06 and sl >= 0.06:
                _add_ch("Tam giác cân (Symmetrical Triangle)", "NEUTRAL", "biên độ hội tụ chờ bùng nổ")
            elif sh > 0.05 and sl > 0.08 and sl > sh + 0.04:
                _add_ch("Nêm tăng (Rising Wedge)", "BEAR", "cảnh báo suy yếu / dễ sập")
            elif sh < -0.08 and sl < -0.05 and sh < sl - 0.04:
                _add_ch("Nêm giảm (Falling Wedge)", "BULL", "nén giảm dễ bật tăng")
            elif sh > 0.07 and sl > 0.07 and abs(sh - sl) <= 0.05:
                _add_ch("Kênh giá tăng (Channel Up)", "BULL", "xu hướng kênh song song lên")
            elif sh < -0.07 and sl < -0.07 and abs(sh - sl) <= 0.05:
                _add_ch("Kênh giá giảm (Channel Down)", "BEAR", "xu hướng kênh song song xuống")

        # Break & Retest (vùng cản cũ từ nửa đầu 30 nến)
        if n >= 16:
            base_zone = all_bars[:-8]
            res_lv = max(b[1] for b in base_zone)
            sup_lv = min(b[2] for b in base_zone)
            recent8 = all_bars[-8:]
            broke_up = any(b[3] > res_lv + 0.15 * atr_val for b in recent8[:-1])
            broke_dn = any(b[3] < sup_lv - 0.15 * atr_val for b in recent8[:-1])
            if broke_up and abs(c0["l"] - res_lv) <= 0.45 * atr_val and last_c > res_lv:
                _add_ch("Break & Retest tăng", "BULL", f"phá & giữ hỗ trợ {res_lv:.1f}")
            if broke_dn and abs(c0["h"] - sup_lv) <= 0.45 * atr_val and last_c < sup_lv:
                _add_ch("Break & Retest giảm", "BEAR", f"phá & giữ kháng cự {sup_lv:.1f}")

    # Tổng hợp bias
    all_pats = candle_pats + chart_pats
    bull_n = sum(1 for p in all_pats if p["bias"] == "BULL")
    bear_n = sum(1 for p in all_pats if p["bias"] == "BEAR")
    if bull_n > bear_n:
        overall_bias = "BULLISH"
    elif bear_n > bull_n:
        overall_bias = "BEARISH"
    elif bull_n > 0 and bear_n > 0:
        overall_bias = "MIXED"
    else:
        overall_bias = "NEUTRAL"

    ev = str(event or "").upper()
    aligned: Optional[bool] = None
    if overall_bias == "BULLISH":
        aligned = (ev == "BUY")
    elif overall_bias == "BEARISH":
        aligned = (ev == "SELL")

    parts = []
    if candle_pats:
        parts.append("Nến: " + ", ".join(p["name"] for p in candle_pats))
    if chart_pats:
        parts.append("Giá: " + ", ".join(f"{p['name']}" + (f" ({p['note']})" if p["note"] else "") for p in chart_pats))
    summary = (" | ".join(parts) + f" [Bias: {overall_bias}]") if parts else "Không phát hiện mẫu nến/giá đặc biệt"

    return {
        "candlestick_patterns": candle_pats,
        "chart_patterns": chart_pats,
        "pattern_bias": overall_bias,
        "aligned_with_signal": aligned,
        "summary": summary,
    }


def _build_session_context(now_vn: datetime) -> dict:
    """Xác định phiên giao dịch vàng theo giờ VN và chất lượng thanh khoản."""
    h = now_vn.hour + now_vn.minute / 60.0
    if 19.5 <= h < 22.5:
        name, quality, note = "London–NY Overlap", "BEST", "Thanh khoản mạnh nhất, breakout vàng mượt nhất."
    elif 22.5 <= h or h < 2.5:
        name, quality, note = "Phiên Mỹ", "GOOD", "Xu hướng rõ nhưng chú ý tin/biến động bất ngờ."
    elif 16.0 <= h < 19.5:
        name, quality, note = "Phiên Âu giữa", "GOOD", "Sóng xu hướng ổn định."
    elif 14.0 <= h < 16.0:
        name, quality, note = "Mở cửa Âu", "CAUTION", "Dễ quét thanh khoản / fakeout đầu phiên."
    elif 2.5 <= h < 6.0:
        name, quality, note = "Giao ngày (Rollover)", "POOR", "Volume mỏng, dễ giãn spread — nên thận trọng."
    else:
        name, quality, note = "Phiên Á", "MODERATE", "Thường tích lũy / biên độ hẹp, dễ quét 2 đầu hộp."
    return {"session": name, "quality": quality, "note": note, "summary": f"{name} ({quality}) — {note}"}


def _build_live_exness_context(sig: dict) -> Optional[dict]:
    """Đối chiếu giá/spread/6-TF MTF trực tiếp từ Exness MT5 feed nếu đang live (age <= 60s)."""
    upd = float(_MT5_FEED.get("updated_at") or 0.0)
    if not upd:
        return None
    age = round(time.time() - upd, 1)
    if age > 60.0:
        return None
    bid = _MT5_FEED.get("bid")
    ask = _MT5_FEED.get("ask")
    spread = _MT5_FEED.get("spread")
    ev = str(sig.get("event", "")).upper()
    entry = float(sig.get("entry") or 0.0)
    ex_px = float(ask if ev == "BUY" and ask is not None else (bid if ev == "SELL" and bid is not None else (bid or ask or 0.0)))
    slip = None
    if ex_px > 0 and entry > 0:
        side = 1.0 if ev == "BUY" else -1.0
        slip = round((ex_px - entry) * side, 2)
    up = dn = fl = 0
    tf_scores = {}
    for tf_k in _MT5_ALLOWED_TFS:
        bars = _MT5_FEED["candles"].get(tf_k, [])
        if len(bars) >= 25:
            info = _calc_tf_mtf_score(bars)
            tf_scores[f"M{tf_k}" if tf_k != "60" else "H1"] = info["label"]
            if info["state"] == "UP":
                up += 1
            elif info["state"] == "DOWN":
                dn += 1
            else:
                fl += 1
    tot = up + dn + fl
    verdict = f"{up}T/{dn}G/{fl}SW" if tot > 0 else "Chưa đủ nến"
    slip_txt = f"lệch Entry {slip:+.2f}$" if slip is not None else "chưa tính lệch"
    return {
        "symbol": _MT5_FEED.get("symbol", "XAUUSD"),
        "age_sec": age,
        "bid": bid,
        "ask": ask,
        "spread_pt": spread,
        "slip_vs_tv_entry_usd": slip,
        "mtf_6tf": tf_scores,
        "mtf_consensus": verdict,
        "summary": f"{_MT5_FEED.get('symbol','XAUUSD')} Bid={bid}/Ask={ask} Sp={spread} | {slip_txt} | MTF6: {verdict}",
    }


def multi_agent_score(sig: dict, base_score: Optional[float], now_vn: datetime, news_info: Optional[dict] = None) -> Optional[dict]:
    """Vòng 1 song song (Bull/Bear/Nến thường/HA) -> Vòng 2 (Cross-Exam Checker) -> Vòng 3 (Risk Judge chấm 5 trụ cột Rubric)."""
    if not (AI_API_KEY and AI_BASE_URL and AI_MODEL):
        return None

    pa_ctx = _parse_recent_bars_context(sig.get("recent_bars"), sig.get("event", ""), sig.get("atr"))
    pat_ctx = _detect_candlestick_and_chart_patterns(sig.get("recent_bars"), sig.get("event", ""), sig.get("atr"))
    major_lv = _compute_major_levels_context(sig)
    mem_ctx = _build_recent_memory(5)
    sess_ctx = _build_session_context(now_vn)
    ex_ctx = _build_live_exness_context(sig)

    payload_dict = {
        "event": sig.get("event"),
        "symbol": sig.get("symbol"),
        "timeframe_min": sig.get("timeframe"),
        "time_vn": now_vn.strftime("%Y-%m-%d %H:%M"),
        "session_context": sess_ctx,
        "exness_live": ex_ctx,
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
        "price_action_context": pa_ctx,
        "detected_patterns": pat_ctx,
        "major_sr_levels": major_lv,
        "recent_memory": mem_ctx,
    }
    ha_dict = {
        "event": sig.get("event"),
        "symbol": sig.get("symbol"),
        "timeframe_min": sig.get("timeframe"),
        "entry": sig.get("entry"),
        "sl": sig.get("sl"),
        "tp1": sig.get("tp1"),
        "ha_body_ratio": sig.get("ha_body_ratio"),
        "ha_upper_wick_ratio": sig.get("ha_upper_wick_ratio"),
        "ha_lower_wick_ratio": sig.get("ha_lower_wick_ratio"),
        "ha_streak": sig.get("ha_streak"),
        "adx": sig.get("adx"),
        "di_p": sig.get("di_p"),
        "di_m": sig.get("di_m"),
        "rsi": sig.get("rsi"),
        "usd_high_news": news_info,
    }
    if base_score is not None:
        payload_dict["baseline_heuristic_pct"] = base_score
    market_json = json.dumps(payload_dict, ensure_ascii=False)
    ha_json = json.dumps(ha_dict, ensure_ascii=False)

    # Vòng 1: Bull, Bear, Nến thường & Nến HA chạy SONG SONG
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_bull = pool.submit(_call_llm, PROMPT_BULL, market_json, 15)
        f_bear = pool.submit(_call_llm, PROMPT_BEAR, market_json, 15)
        f_reg  = pool.submit(_call_llm, PROMPT_REG_VIEW, market_json, 15)
        f_ha   = pool.submit(_call_llm, PROMPT_HA_VIEW, ha_json, 15)
        bull_arg = f_bull.result() or "Không có dữ liệu phản hồi từ Bull Agent."
        bear_arg = f_bear.result() or "Không có dữ liệu phản hồi từ Bear Agent."
        reg_view = _parse_view_json(f_reg.result())
        ha_view  = _parse_view_json(f_ha.result())

    # Vòng 2: Cross-Exam Checker bắt lỗi lập luận & điểm mù
    checker_input = json.dumps(
        {
            "market_data": payload_dict,
            "bull_case": bull_arg,
            "bear_case": bear_arg,
            "regular_candle_view": reg_view,
            "heikin_ashi_view": ha_view,
        },
        ensure_ascii=False,
    )
    checker_raw = _call_llm(PROMPT_CHECKER, checker_input, 15)
    checker_obj = None
    if checker_raw:
        try:
            ct = checker_raw.strip()
            if ct.startswith("```"):
                ct = ct.strip("`").replace("json\n", "", 1).strip()
            co = json.loads(ct)
            checker_obj = {
                "trap_risk": str(co.get("trap_risk", "MEDIUM")).upper(),
                "critique": str(co.get("critique", "")).strip(),
            }
        except Exception:
            checker_obj = {"trap_risk": "MEDIUM", "critique": checker_raw.strip()[:160]}

    # Vòng 3: Risk Judge chấm 5 trụ cột Rubric -> Python tự cộng tổng!
    judge_input = json.dumps(
        {
            "market_data": payload_dict,
            "bull_case": bull_arg,
            "bear_case": bear_arg,
            "regular_candle_view": reg_view,
            "heikin_ashi_view": ha_view,
            "checker_audit": checker_obj,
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
        rubric = parsed.get("rubric") if isinstance(parsed.get("rubric"), dict) else None
        rubric_txt = ""
        if rubric:
            p_mom = max(0, min(25, int(round(float(rubric.get("momentum", 12))))))
            p_str = max(0, min(25, int(round(float(rubric.get("structure_pa", 12))))))
            p_lvl = max(0, min(20, int(round(float(rubric.get("levels_room", 10))))))
            p_mtf = max(0, min(15, int(round(float(rubric.get("mtf_session", 8))))))
            p_exe = max(0, min(15, int(round(float(rubric.get("execution_risk", 8))))))
            raw_win_pct = float(max(5, min(92, p_mom + p_str + p_lvl + p_mtf + p_exe)))
            rubric_txt = f"Động lượng {p_mom}/25 · Cấu trúc {p_str}/25 · Cản {p_lvl}/20 · MTF/Phiên {p_mtf}/15 · Thực thi {p_exe}/15"
        else:
            raw_win_pct = max(5.0, min(92.0, round(float(parsed["win_pct"]), 1)))
        reason = str(parsed.get("reason", "")).strip()
        exec_plan = str(parsed.get("execution_plan", "")).strip()
        invalidate_if = str(parsed.get("invalidate_if", "")).strip()
        if base_score is not None:
            max_allowed = min(92.0, round(base_score + 4.0, 1))
            win_pct = min(raw_win_pct, max_allowed)
            if raw_win_pct > max_allowed:
                reason = f"{reason} [Khóa trần chống thổi điểm: {raw_win_pct:.1f}%→{win_pct:.1f}%]".strip()
        else:
            win_pct = raw_win_pct
        decision = "VÀO LỆNH" if win_pct >= MIN_ENTER_PCT else ("CÂN NHẮC" if win_pct >= MIN_WATCH_PCT else "BỎ QUA")
        return {
            "win_pct": win_pct,
            "decision": decision,
            "reason": reason,
            "bull": bull_arg,
            "bear": bear_arg,
            "reg_view": reg_view,
            "ha_view": ha_view,
            "checker": checker_obj,
            "rubric_txt": rubric_txt,
            "execution_plan": exec_plan,
            "invalidate_if": invalidate_if,
            "session_summary": sess_ctx["summary"],
            "exness_summary": ex_ctx["summary"] if ex_ctx else "",
            "pa_summary": pa_ctx["summary"] if pa_ctx else "",
            "patterns_summary": pat_ctx["summary"] if pat_ctx else "",
            "levels_summary": major_lv["summary"],
            "memory_summary": mem_ctx["summary"],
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
    pg_ok = _init_pg() if DATABASE_URL else False
    return {
        "ok": True,
        "active_model": _ACTIVE_AI_MODEL,
        "use_heuristic": USE_HEURISTIC,
        "storage": "postgres" if pg_ok else "local_jsonl",
        "pg_error": _PG_ERROR if (DATABASE_URL and not pg_ok) else None,
        "signals_logged": len(_load_jsonl(SIGNALS_FILE)),
        "outcomes_logged": len(_load_jsonl(OUTCOMES_FILE)),
    }


def _handle_auto_outcome(sig: dict, now_vn: datetime) -> dict:
    """Tự động khớp thông báo chạm TP1/TP2/TP3/SL/BE từ TradingView vào đúng kèo và ghi outcomes.jsonl."""
    res = str(sig.get("result") or "").upper().strip()
    sym = str(sig.get("symbol") or "XAUUSD").upper().replace("/", "")
    tf = str(sig.get("timeframe") or "").strip()
    ev_entry = float(sig.get("entry") or 0.0)
    hit_price = sig.get("price") or ev_entry

    if not res:
        return {"ok": True, "ignored": "empty_outcome_result"}

    signals = _load_jsonl(SIGNALS_FILE)
    outcomes_list = _load_jsonl(OUTCOMES_FILE)
    outcomes_map = {o["signal_id"]: bool(o.get("hit_tp1")) for o in outcomes_list if "signal_id" in o}

    matched = None
    # Ưu tiên 1: khớp (symbol, timeframe, entry <= $1.2) mới nhất
    if ev_entry > 0:
        for s in reversed(signals):
            s_sym = str(s.get("symbol") or "").upper().replace("/", "")
            s_tf = str(s.get("timeframe") or "").strip()
            s_entry = float(s.get("entry") or 0.0)
            if s_sym == sym and s_tf == tf and s_entry > 0 and abs(s_entry - ev_entry) <= 1.2:
                matched = s
                break
    # Ưu tiên 2: khớp kèo chưa có kết quả mới nhất trên cùng (symbol, timeframe)
    if matched is None:
        for s in reversed(signals):
            s_sym = str(s.get("symbol") or "").upper().replace("/", "")
            s_tf = str(s.get("timeframe") or "").strip()
            if s_sym == sym and s_tf == tf and s.get("signal_id") not in outcomes_map:
                matched = s
                break
    # Ưu tiên 3 (cho TP2/TP3/SL+/BE): lấy kèo mới nhất trên cùng (symbol, timeframe)
    if matched is None and res in ("TP2", "TP3", "SL+", "BE"):
        for s in reversed(signals):
            s_sym = str(s.get("symbol") or "").upper().replace("/", "")
            s_tf = str(s.get("timeframe") or "").strip()
            if s_sym == sym and s_tf == tf:
                matched = s
                break

    recorded = False
    matched_sid = matched.get("signal_id") if matched else None
    matched_dir = f"{matched.get('event')} " if matched else ""
    matched_ai = f"{matched.get('decision')} ({matched.get('score')}%)" if matched else "Không khớp kèo cũ"

    if matched_sid and matched_sid not in outcomes_map:
        if res in ("TP1", "TP2", "TP3", "SL+"):
            _append_jsonl(OUTCOMES_FILE, {
                "signal_id": matched_sid,
                "hit_tp1": True,
                "result": res,
                "auto": True,
                "price": hit_price,
                "ts_vn": sig["ts_vn"],
            })
            recorded = True
        elif res == "SL":
            _append_jsonl(OUTCOMES_FILE, {
                "signal_id": matched_sid,
                "hit_tp1": False,
                "result": res,
                "auto": True,
                "price": hit_price,
                "ts_vn": sig["ts_vn"],
            })
            recorded = True

    all_outs = _load_jsonl(OUTCOMES_FILE)
    total_out = len(all_outs)
    wins = sum(1 for o in all_outs if o.get("hit_tp1"))
    wr_txt = f"{wins * 100.0 / total_out:.1f}%" if total_out > 0 else "—"

    icon_map = {"TP1": "✅", "TP2": "🎯", "TP3": "🏆", "SL": "❌", "BE": "🛡️", "SL+": "🛡️"}
    icon = icon_map.get(res, "📌")
    title = f"TỰ GHI NHẬN: {res}" if recorded else f"CHẠM {res}"
    lines = [
        f"{icon} <b>{title} — {matched_dir}{sym} M{tf}</b>",
        f"Giá: <code>{hit_price}</code> | Entry kèo: <code>{matched.get('entry') if matched else ev_entry}</code> | Lúc: {sig['ts_vn']} (VN)",
        f"AI trước đó: {matched_ai}",
    ]
    if matched_sid:
        lines.append(f"ID: <code>{matched_sid}</code> | Đã học: <b>{total_out}</b> lệnh (WR TP1: <b>{wr_txt}</b>)")
    else:
        lines.append("⚠️ Chưa tìm thấy kèo mở tương ứng trên server (có thể vừa redeploy).")
    sent = send_telegram("\n".join(lines))
    return {
        "ok": True,
        "event": "OUTCOME",
        "result": res,
        "matched_signal_id": matched_sid,
        "recorded": recorded,
        "total_outcomes": total_out,
        "telegram_sent": sent,
    }


def _process_and_send_signal(sig: dict, now_vn: datetime) -> dict:
    ev_up = str(sig.get("event", "")).upper()
    if ev_up == "OUTCOME":
        return _handle_auto_outcome(sig, now_vn)
    if ev_up == "REV":
        msg = (
            f"⚠️ <b>DẤU HIỆU ĐẢO CHIỀU ({sig.get('symbol')} {sig.get('timeframe')}m)</b>\n"
            f"Giá: <code>{sig.get('entry')}</code> | Lúc: {sig['ts_vn']} (VN)"
        )
        sent = send_telegram(msg)
        return {"ok": True, "event": "REV", "telegram_sent": sent}

    now_utc = datetime.now(timezone.utc)
    news_info = check_usd_high_impact_news(now_utc)

    note = ""
    bull_txt = ""
    bear_txt = ""
    judge_txt = ""
    ma_res = None

    if not USE_HEURISTIC:
        # CHẾ ĐỘ THUẦN 3-AGENT AI (tạm bỏ HEURISTIC & VETO cứng để test khả năng tự phân tích của AI)
        reasons = [
            "Chế độ: THUẦN 3-AGENT AI (đã tắt chấm điểm HEURISTIC)",
            f"ADX={sig.get('adx')} | RSI={sig.get('rsi')} | M15={sig.get('mtf_15m')} | H1={sig.get('mtf_60m')}",
            f"ATR ratio={sig.get('atr_ratio')} | Vol ratio={sig.get('vol_ratio')} | EMA dist={sig.get('ema_dist_atr')} ATR",
            f"Râu trên={sig.get('upper_wick_ratio')} | Râu dưới={sig.get('lower_wick_ratio')} | RealClose={sig.get('real_close')}",
        ]
        if news_info and news_info.get("in_window"):
            reasons.append(f"⚠️ Tin đỏ USD: {news_info.get('title')} ({news_info.get('minutes_away')}p)")
        ma_res = multi_agent_score(sig, None, now_vn, news_info)
        if ma_res is not None:
            score = ma_res["win_pct"]
            decision = ma_res["decision"]
            bull_txt = ma_res["bull"]
            bear_txt = ma_res["bear"]
            judge_txt = ma_res["reason"]
            engine = "AGENTS_PURE"
            if ma_res.get("rubric_txt"):
                reasons.append(f"Chấm 5 trụ: {ma_res['rubric_txt']}")
            if ma_res.get("checker") and ma_res["checker"].get("critique"):
                reasons.append(f"Kiểm toán [{ma_res['checker'].get('trap_risk','?')}]: {ma_res['checker']['critique']}")
            if ma_res.get("execution_plan"):
                reasons.append(f"Kế hoạch: {ma_res['execution_plan']}")
            if ma_res.get("invalidate_if"):
                reasons.append(f"Hủy kèo nếu: {ma_res['invalidate_if']}")
            if ma_res.get("session_summary"):
                reasons.append(f"Phiên: {ma_res['session_summary']}")
            if ma_res.get("exness_summary"):
                reasons.append(f"Exness MT5: {ma_res['exness_summary']}")
            if ma_res.get("pa_summary"):
                reasons.append(f"PA 30 nến: {ma_res['pa_summary']}")
            if ma_res.get("patterns_summary"):
                reasons.append(f"Mô hình: {ma_res['patterns_summary']}")
            if ma_res.get("levels_summary"):
                reasons.append(f"Cản lớn: {ma_res['levels_summary']}")
            if ma_res.get("memory_summary"):
                reasons.append(f"Trí nhớ: {ma_res['memory_summary']}")
        else:
            score = 0.0
            decision = "BỎ QUA"
            engine = "AI_OFFLINE"
            judge_txt = "3-Agent AI lỗi hoặc timeout — tạm bỏ qua cho an toàn."
    else:
        score, engine, reasons = score_signal(sig, now_vn, news_info)
        vetoes = evaluate_hard_vetoes(sig, news_info)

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
    reg_view = ma_res.get("reg_view") if ma_res else None
    ha_view = ma_res.get("ha_view") if ma_res else None
    sig.update({
        "score": score,
        "engine": engine,
        "decision": decision,
        "reasons": reasons,
        "usd_news": news_info,
        "bull": bull_txt,
        "bear": bear_txt,
        "judge": judge_txt,
        "reg_view": reg_view,
        "ha_view": ha_view,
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
    if reg_view or ha_view:
        lines.append("")
        lines.append("<b>📊 SO SÁNH 2 GÓC NHÌN:</b>")
        if reg_view:
            lines.append(f"• <b>Nến thường ({reg_view['win_pct']:.1f}%):</b> {reg_view['reason']}")
        if ha_view:
            lines.append(f"• <b>Nến HA ({ha_view['win_pct']:.1f}%):</b> {ha_view['reason']}")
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


_MT5_FEED: dict = {
    "symbol": "XAUUSD",
    "bid": None,
    "ask": None,
    "spread": None,
    "updated_at": 0.0,
    "updated_vn": "",
    "candles": {},
}
_MT5_PG_SAVE_TS = 0.0
_MT5_ALLOWED_TFS = ("1", "2", "3", "5", "6", "15", "60")


class MT5CandlesPayload(BaseModel):
    secret: Optional[str] = None
    symbol: str = "XAUUSD"
    bid: Optional[float] = None
    ask: Optional[float] = None
    spread: Optional[float] = None
    candles: dict[str, list[dict]] = Field(default_factory=dict)


def _merge_mt5_bars(existing: list[dict], incoming: list[dict], limit: int = 260) -> list[dict]:
    by_time: dict[int, dict] = {}
    for b in existing:
        try:
            t = int(b["time"])
            by_time[t] = {
                "time": t,
                "open": float(b["open"]),
                "high": float(b["high"]),
                "low": float(b["low"]),
                "close": float(b["close"]),
                "volume": float(b.get("volume", 0) or 0),
            }
        except Exception:
            continue
    for b in incoming:
        try:
            t = int(b["time"])
            by_time[t] = {
                "time": t,
                "open": round(float(b["open"]), 3),
                "high": round(float(b["high"]), 3),
                "low": round(float(b["low"]), 3),
                "close": round(float(b["close"]), 3),
                "volume": float(b.get("volume", 0) or 0),
            }
        except Exception:
            continue
    ordered = [by_time[k] for k in sorted(by_time.keys())]
    return ordered[-limit:]


@app.post("/api/mt5/candles")
def api_push_mt5_candles(payload: MT5CandlesPayload):
    global _MT5_PG_SAVE_TS
    _check_secret(payload.secret)
    now_ts = time.time()
    now_vn = datetime.now(VN_TZ)
    _MT5_FEED["symbol"] = (payload.symbol or "XAUUSD").strip()
    if payload.bid is not None:
        _MT5_FEED["bid"] = round(float(payload.bid), 3)
    if payload.ask is not None:
        _MT5_FEED["ask"] = round(float(payload.ask), 3)
    if payload.spread is not None:
        _MT5_FEED["spread"] = round(float(payload.spread), 2)
    _MT5_FEED["updated_at"] = now_ts
    _MT5_FEED["updated_vn"] = now_vn.strftime("%H:%M:%S")
    updated_tfs = []
    for tf, bars in (payload.candles or {}).items():
        tf_k = str(tf).strip()
        if tf_k not in _MT5_ALLOWED_TFS or not isinstance(bars, list):
            continue
        cur = _MT5_FEED["candles"].get(tf_k, [])
        _MT5_FEED["candles"][tf_k] = _merge_mt5_bars(cur, bars, limit=600)
        updated_tfs.append(tf_k)
    need_init = any(len(_MT5_FEED["candles"].get(t, [])) < 120 for t in _MT5_ALLOWED_TFS)
    # Lưu snapshot vào Postgres định kỳ mỗi 30s (nếu đã gắn DATABASE_URL)
    if DATABASE_URL and (now_ts - _MT5_PG_SAVE_TS >= 30.0) and _init_pg():
        _MT5_PG_SAVE_TS = now_ts
        try:
            _kv_save("mt5_feed", _MT5_FEED, DATA_DIR / "mt5_feed.json")
        except Exception:
            pass
    return {"ok": True, "updated_tfs": updated_tfs, "updated_vn": _MT5_FEED["updated_vn"], "need_init": need_init}


@app.get("/api/mt5/candles")
def api_get_mt5_candles(request: Request, tf: str = "3"):
    ok_sess, _, _, _ = _get_session(request)
    if not ok_sess:
        raise HTTPException(status_code=401, detail="Unauthorized")
    tf_k = str(tf).strip()
    if tf_k not in _MT5_ALLOWED_TFS:
        tf_k = "3"
    # Nạp snapshot từ Postgres 1 lần sau restart nếu RAM trống
    if not _MT5_FEED["candles"] and DATABASE_URL and _init_pg():
        try:
            snap = _kv_load("mt5_feed", DATA_DIR / "mt5_feed.json")
            if isinstance(snap, dict) and snap.get("candles"):
                _MT5_FEED.update(snap)
        except Exception:
            pass
    age = round(time.time() - float(_MT5_FEED.get("updated_at") or 0.0), 1) if _MT5_FEED.get("updated_at") else None
    bars = _MT5_FEED["candles"].get(tf_k, [])
    return {
        "ok": True,
        "symbol": _MT5_FEED.get("symbol", "XAUUSD"),
        "tf": tf_k,
        "bid": _MT5_FEED.get("bid"),
        "ask": _MT5_FEED.get("ask"),
        "spread": _MT5_FEED.get("spread"),
        "updated_vn": _MT5_FEED.get("updated_vn", ""),
        "age_sec": age,
        "live": bool(age is not None and age <= 15.0),
        "candles": bars,
    }


def _calc_tf_mtf_score(bars: list[dict]) -> dict:
    """Tính điểm đồng thuận thật [-100..+100] trên nến MT5 cho 1 khung (EMA 9/21 HA + DI 12 / ADX 4)."""
    if len(bars) < 25:
        return {"score": 0, "state": "NONE", "label": "—", "trend": "—", "adx": 0.0}
    ha_o, ha_c = [], []
    for i, b in enumerate(bars):
        o, h, l, c = float(b["open"]), float(b["high"]), float(b["low"]), float(b["close"])
        hc = (o + h + l + c) / 4.0
        ho = (o + c) / 2.0 if i == 0 else (ha_o[i - 1] + ha_c[i - 1]) / 2.0
        ha_o.append(ho)
        ha_c.append(hc)
    ef = es = ha_c[0]
    kf, ks = 2.0 / 10.0, 2.0 / 22.0
    for c in ha_c[1:]:
        ef = c * kf + ef * (1.0 - kf)
        es = c * ks + es * (1.0 - ks)
    a_l, a_s = 1.0 / 12.0, 1.0 / 4.0
    r_tr = r_p = r_m = r_dx = 0.0
    p_i = m_i = adx = 0.0
    for i in range(1, len(bars)):
        up_m = float(bars[i]["high"]) - float(bars[i - 1]["high"])
        dn_m = float(bars[i - 1]["low"]) - float(bars[i]["low"])
        pdm = up_m if (up_m > dn_m and up_m > 0) else 0.0
        mdm = dn_m if (dn_m > up_m and dn_m > 0) else 0.0
        tr = max(
            float(bars[i]["high"]) - float(bars[i]["low"]),
            abs(float(bars[i]["high"]) - float(bars[i - 1]["close"])),
            abs(float(bars[i]["low"]) - float(bars[i - 1]["close"])),
        )
        if i == 1:
            r_tr, r_p, r_m = tr, pdm, mdm
        else:
            r_tr = a_l * tr + (1.0 - a_l) * r_tr
            r_p = a_l * pdm + (1.0 - a_l) * r_p
            r_m = a_l * mdm + (1.0 - a_l) * r_m
        p_i = (100.0 * r_p / r_tr) if r_tr > 0 else 0.0
        m_i = (100.0 * r_m / r_tr) if r_tr > 0 else 0.0
        dx = 100.0 * abs(p_i - m_i) / ((p_i + m_i) or 1.0)
        r_dx = dx if i == 1 else a_s * dx + (1.0 - a_s) * r_dx
        adx = r_dx
    # Quy đổi về [-100..+100]
    di_diff = p_i - m_i
    ema_bias = 28.0 if ef > es else -28.0
    score = int(max(-100, min(100, round(ema_bias + di_diff * 1.45))))
    if score >= 18:
        st, lb = "UP", "Tăng"
    elif score <= -18:
        st, lb = "DOWN", "Giảm"
    else:
        st, lb = "FLAT", "Sideways"
    return {"score": score, "state": st, "label": lb, "adx": round(adx, 1), "di_p": round(p_i, 1), "di_m": round(m_i, 1)}


@app.get("/api/mt5/mtf")
def api_get_mt5_mtf(request: Request):
    ok_sess, _, _, _ = _get_session(request)
    if not ok_sess:
        raise HTTPException(status_code=401, detail="Unauthorized")
    items = []
    up = dn = fl = 0
    for tf_k in _MT5_ALLOWED_TFS:
        bars = _MT5_FEED["candles"].get(tf_k, [])
        info = _calc_tf_mtf_score(bars)
        info["tf"] = f"M{tf_k}" if tf_k != "60" else "H1"
        info["tf_raw"] = tf_k
        if info["state"] == "UP":
            up += 1
        elif info["state"] == "DOWN":
            dn += 1
        elif info["state"] == "FLAT":
            fl += 1
        items.append(info)
    total_valid = up + dn + fl
    if total_valid == 0:
        verdict = "Chưa có dữ liệu đồng thuận"
    elif up >= 4:
        verdict = f"Đồng thuận {up}/{total_valid} TĂNG"
    elif dn >= 4:
        verdict = f"Đồng thuận {dn}/{total_valid} GIẢM"
    else:
        verdict = f"Phân hóa ({up}T / {dn}G / {fl}SW)"
    bars3 = _MT5_FEED["candles"].get("3") or _MT5_FEED["candles"].get("5") or []
    rng_pct = 0.0
    if bars3:
        sub = bars3[-60:]
        hi = max(float(b["high"]) for b in sub)
        lo = min(float(b["low"]) for b in sub)
        last = float(sub[-1]["close"])
        if last > 0:
            rng_pct = round((hi - lo) / last * 100.0, 2)
    return {
        "ok": True,
        "verdict": verdict,
        "up": up,
        "down": dn,
        "flat": fl,
        "range_pct": rng_pct,
        "items": items,
    }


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
        "model": _ACTIVE_AI_MODEL,
        "storage": "postgres" if (_init_pg() if DATABASE_URL else False) else "local_jsonl",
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
  :root{
    --bg:#050608;--bg2:#090b10;
    --card:#0a0c11;--card2:#0f1218;
    --line:rgba(245,197,66,.22);--line-hi:rgba(245,197,66,.46);--line-soft:rgba(255,255,255,.08);
    --txt:#f4f4f5;--muted:#9ca3af;
    --gold:#f5c542;--gold-bright:#facc15;--gold-dim:rgba(245,197,66,.12);
    --green:#22c55e;--amber:#f59e0b;--red:#ef4444;--blue:#38bdf8;--violet:#a78bfa;
  }
  *{box-sizing:border-box}
  body{
    margin:0;min-height:100vh;color:var(--txt);padding:12px 14px 36px;
    font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
    background:
      radial-gradient(900px 360px at 18% -10%,rgba(245,197,66,.08),transparent 62%),
      radial-gradient(760px 320px at 90% -10%,rgba(245,197,66,.05),transparent 60%),
      var(--bg);
    -webkit-font-smoothing:antialiased;
  }
  .wrap{max-width:1460px;margin:0 auto}
  /* Compact Gold Header */
  header{
    display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;
    padding:10px 14px;margin-bottom:12px;border-radius:12px;
    background:linear-gradient(180deg,#0f1218,#090b0f);
    border:1px solid var(--line-hi);
    box-shadow:0 8px 24px rgba(0,0,0,.45),inset 0 1px 0 rgba(245,197,66,.12);
  }
  .title{display:flex;align-items:center;gap:10px}
  .logo{
    width:34px;height:34px;border-radius:9px;display:grid;place-items:center;flex-shrink:0;
    background:rgba(245,197,66,.14);border:1px solid var(--line-hi);font-size:16px;
    box-shadow:0 0 16px rgba(245,197,66,.20);
  }
  h1{font-size:15.5px;margin:0;display:flex;align-items:center;gap:7px;flex-wrap:wrap}
  .brand-gold{color:var(--gold-bright);font-weight:800;letter-spacing:.01em}
  .live-chip{
    display:inline-flex;align-items:center;gap:5px;font-size:10px;font-weight:700;letter-spacing:.06em;
    color:#4ade80;background:rgba(34,197,94,.12);border:1px solid rgba(34,197,94,.36);
    padding:2px 7px;border-radius:99px;text-transform:uppercase;
  }
  .dot{width:6px;height:6px;border-radius:50%;background:var(--green);box-shadow:0 0 8px var(--green);animation:pulse 1.8s infinite}
  @keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.5;transform:scale(.82)}}
  .meta-row{display:flex;flex-wrap:wrap;gap:5px;margin-top:3px;align-items:center}
  .chip{
    display:inline-flex;align-items:center;gap:4px;font-size:10.5px;font-weight:600;
    padding:2px 7px;border-radius:5px;color:var(--muted);
    background:rgba(255,255,255,.04);border:1px solid var(--line-soft);
  }
  .chip.ok{color:#4ade80;border-color:rgba(34,197,94,.32);background:rgba(34,197,94,.09)}
  .chip.warn{color:#fcd34d;border-color:rgba(245,197,66,.35);background:rgba(245,197,66,.10)}
  .chip.blue{color:#7dd3fc;border-color:rgba(56,189,248,.32);background:rgba(56,189,248,.09)}
  .sub{font-size:11.5px;color:var(--muted)}
  /* Buttons */
  .btn{
    background:rgba(255,255,255,.03);border:1px solid var(--line);color:var(--txt);
    padding:6px 11px;border-radius:8px;cursor:pointer;font-size:12px;font-weight:700;
    transition:all .15s ease;display:inline-flex;align-items:center;gap:5px;
  }
  .btn:hover{background:rgba(245,197,66,.10);border-color:var(--line-hi);color:#fde68a}
  .btn.active{background:var(--gold-bright);border-color:var(--gold-bright);color:#09090b;box-shadow:0 0 14px rgba(245,197,66,.30)}
  .btn-key{border-color:var(--line-hi);color:#fde68a;background:rgba(245,197,66,.08)}
  .btn-adm{border-color:rgba(167,139,250,.45);color:#ddd6fe;background:rgba(167,139,250,.09)}
  /* Terminal 2-Col Grid (HorizonKing Style) */
  .terminal{display:grid;grid-template-columns:minmax(0,1fr) 316px;gap:12px;margin-bottom:14px;align-items:start}
  .hk-card{
    background:linear-gradient(180deg,#0c0f14,#07090d);
    border:1px solid var(--line-hi);border-radius:12px;overflow:hidden;
    box-shadow:0 12px 32px rgba(0,0,0,.45),inset 0 1px 0 rgba(245,197,66,.10);
  }
  .hk-top{
    display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;
    padding:10px 14px;border-bottom:1px solid var(--line);background:rgba(245,197,66,.03);
  }
  .sym-badge{
    display:inline-flex;align-items:center;gap:8px;padding:5px 11px;border-radius:9px;
    background:#12151c;border:1px solid var(--line-hi);font-weight:800;font-size:13px;
  }
  .sym-badge .au{
    width:22px;height:22px;border-radius:50%;display:grid;place-items:center;font-size:10px;font-weight:800;
    background:rgba(245,197,66,.20);color:var(--gold-bright);border:1px solid var(--line-hi);
  }
  .price-big{font-size:26px;font-weight:800;font-variant-numeric:tabular-nums;letter-spacing:-.02em;color:#fff;line-height:1}
  .hk-tools{
    display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;
    padding:8px 12px;border-bottom:1px solid var(--line);background:#080a0e;
  }
  .seg{display:inline-flex;gap:4px;padding:3px;border-radius:9px;background:#040507;border:1px solid var(--line);flex-wrap:wrap}
  .seg .btn{border:1px solid transparent;background:transparent;padding:5px 10px;border-radius:6px;font-size:12px;color:#cbd5e1}
  .seg .btn:hover{background:rgba(245,197,66,.10);color:#fde68a;border-color:transparent}
  .seg .btn.active{background:var(--gold-bright);border-color:var(--gold-bright);color:#09090b;font-weight:800}
  .chk-btn{
    padding:5px 11px;border-radius:8px;border:1px solid var(--line);background:#0d1016;color:var(--muted);
    font-size:11.5px;font-weight:700;cursor:pointer;display:inline-flex;align-items:center;gap:6px;transition:all .15s;
  }
  .chk-btn.on{border-color:var(--gold-bright);color:var(--gold-bright);background:rgba(245,197,66,.10)}
  .chart-ohlc{
    position:absolute;top:8px;left:10px;z-index:6;pointer-events:none;
    background:rgba(5,6,8,.76);border:1px solid rgba(245,197,66,.18);border-radius:6px;
    padding:3px 8px;font-size:11px;color:#d1d5db;font-variant-numeric:tabular-nums;
  }
  .pane-lbl{
    display:flex;align-items:center;justify-content:space-between;
    padding:3px 10px;font-size:10.5px;font-weight:700;letter-spacing:.04em;
    border-top:1px solid rgba(245,197,66,.18);background:#06080b;color:var(--gold);
  }
  .bal-wrap{padding:9px 14px;border-top:1px solid rgba(245,197,66,.20);background:#07090d}
  .bal-bar{height:5px;background:#ef4444;border-radius:99px;overflow:hidden;margin-top:6px}
  .bal-bar>div{height:100%;background:#22c55e;transition:width .35s ease}
  /* Right Sidebar */
  .side{display:grid;gap:12px}
  .s-card{
    background:linear-gradient(180deg,#0d1016,#080a0e);
    border:1px solid var(--line-hi);border-radius:12px;padding:12px 13px;
    box-shadow:0 8px 22px rgba(0,0,0,.38);
  }
  .s-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;font-size:13px;font-weight:800;color:#fde68a}
  .mtf-verdict{
    text-align:center;font-size:11.5px;font-weight:700;padding:6px 8px;border-radius:7px;margin-bottom:10px;
    background:#050608;border:1px solid var(--line);color:#d1d5db;
  }
  .mtf-row{display:grid;grid-template-columns:34px 1fr 48px;gap:8px;align-items:center;font-size:11.5px;margin-bottom:6px}
  .mtf-track{height:6px;background:#161922;border-radius:99px;position:relative;overflow:hidden}
  .mtf-track::after{content:"";position:absolute;left:50%;top:0;bottom:0;width:1px;background:rgba(255,255,255,.22)}
  .mtf-fill{position:absolute;top:0;bottom:0;border-radius:99px;transition:all .3s ease}
  .s-kv{display:flex;align-items:center;justify-content:space-between;font-size:12px;padding:4px 0;border-bottom:1px solid rgba(255,255,255,.05)}
  .s-kv:last-child{border-bottom:none}
  .s-kv span{color:var(--muted)}
  .s-kv b{color:#f4f4f5;font-variant-numeric:tabular-nums}
  /* News Banner */
  .banner{
    display:flex;align-items:center;gap:9px;
    background:rgba(245,197,66,.09);border:1px solid var(--line-hi);color:#fde68a;
    padding:8px 13px;border-radius:10px;margin-bottom:12px;font-size:12.5px;
  }
  .banner.danger{background:rgba(239,68,68,.16);border-color:rgba(239,68,68,.55);color:#fecaca}
  /* KPI Grid */
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:12px}
  .kpi{
    position:relative;overflow:hidden;border-radius:11px;padding:11px 13px;
    background:#0a0c11;border:1px solid var(--line);
    transition:border-color .15s ease;
  }
  .kpi:hover{border-color:var(--line-hi)}
  .kpi::before{content:"";position:absolute;left:0;right:0;top:0;height:2px;background:var(--accent,var(--gold))}
  .kpi .lbl{font-size:10.5px;color:var(--muted);margin-bottom:4px;font-weight:700;letter-spacing:.03em;text-transform:uppercase}
  .kpi .val{font-size:21px;font-weight:800;font-variant-numeric:tabular-nums;line-height:1.1}
  .kpi .hint{font-size:11px;color:var(--muted);margin-top:3px}
  .bar{height:5px;background:rgba(255,255,255,.07);border-radius:99px;overflow:hidden;margin-top:7px}
  .bar>div{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--gold),var(--green))}
  .panel{background:#0a0c11;border:1px solid var(--line-hi);border-radius:12px;padding:12px 14px;margin-bottom:12px}
  .filters{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;margin-bottom:10px}
  /* Signal Cards */
  .sig{
    position:relative;overflow:hidden;background:#0b0d12;border:1px solid var(--line);
    border-radius:12px;padding:14px 15px 14px 18px;margin-bottom:10px;
    transition:border-color .15s ease;
  }
  .sig:hover{border-color:var(--line-hi)}
  .sig::before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--bar-c,var(--line))}
  .sig.st-enter{--bar-c:var(--green)}
  .sig.st-watch{--bar-c:var(--gold-bright)}
  .sig.st-skip{--bar-c:var(--red)}
  .sig-top{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between}
  .pill{display:inline-flex;align-items:center;gap:4px;font-size:11px;font-weight:700;padding:3px 9px;border-radius:99px}
  .pill.enter{background:rgba(34,197,94,.16);color:#4ade80;border:1px solid rgba(34,197,94,.38)}
  .pill.watch{background:rgba(245,197,66,.16);color:#fde68a;border:1px solid rgba(245,197,66,.40)}
  .pill.skip{background:rgba(239,68,68,.16);color:#f87171;border:1px solid rgba(239,68,68,.38)}
  .pill.side-buy{background:rgba(56,189,248,.14);color:#7dd3fc;border:1px solid rgba(56,189,248,.3)}
  .pill.side-sell{background:rgba(244,63,94,.14);color:#fda4af;border:1px solid rgba(244,63,94,.3)}
  .ring{width:50px;height:50px;border-radius:50%;display:grid;place-items:center;flex-shrink:0;background:conic-gradient(var(--rc) calc(var(--pct) * 1%),rgba(255,255,255,.08) 0)}
  .ring>span{width:40px;height:40px;border-radius:50%;background:#07090d;display:grid;place-items:center;font-size:11.5px;font-weight:800;font-variant-numeric:tabular-nums;color:var(--rc)}
  .levels{display:grid;grid-template-columns:repeat(auto-fit,minmax(88px,1fr));gap:6px;margin:10px 0}
  .lv{background:#050608;border:1px solid var(--line-soft);border-radius:8px;padding:6px 8px}
  .lv span{display:block;font-size:9.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);font-weight:700}
  .lv b{display:block;font-size:13px;font-variant-numeric:tabular-nums;margin-top:2px;color:var(--txt)}
  .lv.lv-entry b{color:var(--gold-bright)}
  .lv.lv-sl b{color:#f87171}
  .lv.lv-tp b{color:#4ade80}
  .dual{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:8px;margin:8px 0}
  .dv-box{background:#050608;border:1px solid var(--line-soft);border-radius:9px;padding:9px 11px}
  .dv-head{display:flex;align-items:center;justify-content:space-between;font-size:12px;font-weight:700;margin-bottom:5px}
  .dv-bar{height:4px;background:rgba(255,255,255,.07);border-radius:99px;overflow:hidden;margin-bottom:6px}
  .dv-bar>div{height:100%;border-radius:99px}
  .dv-txt{font-size:12px;color:#d1d5db;line-height:1.45}
  .agents{display:grid;gap:6px;margin-top:8px}
  .ag-row{padding:8px 11px;border-radius:8px;font-size:12.5px;line-height:1.45;background:#0f1218;border:1px solid var(--line-soft);border-left:3px solid var(--ag-c,var(--line))}
  .ag-bull{--ag-c:var(--green)}
  .ag-bear{--ag-c:var(--red)}
  .ag-judge{--ag-c:var(--gold-bright);background:rgba(245,197,66,.06);border-color:rgba(245,197,66,.22)}
  .actions{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;margin-top:10px;padding-top:9px;border-top:1px solid var(--line-soft)}
  .btn-tp{border-color:rgba(34,197,94,.45);color:#4ade80;background:rgba(34,197,94,.08)}
  .btn-sl{border-color:rgba(239,68,68,.45);color:#f87171;background:rgba(239,68,68,.08)}
  details{margin-top:8px;font-size:12px;color:var(--muted)}
  summary{cursor:pointer;color:var(--gold-bright);font-weight:600;padding:3px 0}
  details ul{margin:6px 0 0;padding-left:18px;display:grid;gap:4px}
  details li{line-height:1.45;color:#d1d5db}
  .empty{text-align:center;color:var(--muted);padding:38px 16px;background:#0a0c11;border:1px dashed var(--line-hi);border-radius:12px}
  .empty .ic{font-size:26px;margin-bottom:6px;display:block}
  @media (max-width:1024px){.terminal{grid-template-columns:1fr}}
  @media (max-width:640px){body{padding:10px 8px 28px}.grid{grid-template-columns:repeat(2,1fr)}.levels{grid-template-columns:repeat(3,1fr)}.price-big{font-size:21px}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title">
      <div class="logo">⚡</div>
      <div>
        <h1><span class="brand-gold">AUTOBOT PRIME</span> <span style="font-weight:600;color:#cbd5e1;font-size:12.5px">Gold AI Terminal</span> <span class="live-chip"><span class="dot"></span>LIVE</span></h1>
        <div class="meta-row" id="subtitle"><span class="chip">Đang tải dữ liệu...</span></div>
      </div>
    </div>
    <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
      <button class="btn btn-key" id="redeemBtn" onclick="redeemKey()">🔑 Nhập Key</button>
      <button class="btn btn-adm" id="adminBtn" style="display:none" onclick="toggleAdmin()">⚙️ Quản lý Key</button>
      <button class="btn" onclick="loadData()">↻ Làm mới</button>
      <button class="btn" onclick="logout()">Đăng xuất</button>
    </div>
  </header>

  <div id="adminPanel" style="display:none" class="panel">
    <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;margin-bottom:10px">
      <b style="font-size:13.5px;color:#fde68a">🔑 Tạo &amp; Quản lý License Key</b>
      <span class="sub" id="keyStorageNote">Đang kiểm tra bộ nhớ...</span>
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px">
      <input id="keyNote" placeholder="Ghi chú (vd: Anh Nam, khách Telegram)" style="flex:1;min-width:190px;background:#050608;border:1px solid var(--line-hi);color:var(--txt);padding:8px 11px;border-radius:8px;outline:none"/>
      <button class="btn" onclick="createKey(1)">+ 1 ngày</button>
      <button class="btn" onclick="createKey(7)">+ 7 ngày</button>
      <button class="btn" onclick="createKey(30)">+ 1 tháng</button>
      <button class="btn" onclick="createKey(90)">+ 3 tháng</button>
      <button class="btn btn-key" onclick="createKey(0)">+ Vĩnh viễn</button>
    </div>
    <div id="keyList" class="sub">Đang tải danh sách key...</div>
  </div>

  <div id="newsBanner"></div>

  <!-- HORIZONKING-STYLE 2-COLUMN TERMINAL -->
  <div class="terminal">
    <div class="hk-card" id="terminalCard">
      <div class="hk-top">
        <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap">
          <div class="sym-badge"><span class="au">Au</span><span id="chartSymChip">XAUUSD</span></div>
          <div>
            <div style="display:flex;align-items:baseline;gap:8px;flex-wrap:wrap">
              <span class="price-big" id="liveBigPrice">—</span>
              <span class="chip warn" id="mt5StatusChip">⏳ MT5 chờ kết nối</span>
              <span class="sub" id="chartChgTxt"></span>
            </div>
          </div>
        </div>
        <div class="sub" id="liveHLC" style="font-variant-numeric:tabular-nums"></div>
      </div>

      <div class="hk-tools">
        <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
          <div class="seg" id="tfBtns">
            <button class="btn" data-tf="1" onclick="setTF('1')">M1</button>
            <button class="btn" data-tf="2" onclick="setTF('2')">M2</button>
            <button class="btn active" data-tf="3" onclick="setTF('3')">M3</button>
            <button class="btn" data-tf="5" onclick="setTF('5')">M5</button>
            <button class="btn" data-tf="6" onclick="setTF('6')">M6</button>
            <button class="btn" data-tf="15" onclick="setTF('15')">M15</button>
            <button class="btn" data-tf="60" onclick="setTF('60')">H1</button>
          </div>
          <span class="chip" id="mt5IndChip" style="display:none"></span>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
          <button class="chk-btn on" id="indToggleBtn" onclick="toggleInd()">✓ EMA/DI</button>
          <button class="chk-btn on" id="srToggleBtn" onclick="toggleSR()">S/R: Gọn</button>
          <div class="seg" id="srcBtns">
            <button class="btn active" data-src="mt5" onclick="setSource('mt5')">MT5</button>
            <button class="btn" data-src="tv" onclick="setSource('tv')">TV</button>
          </div>
          <button class="btn" onclick="toggleFS()" title="Phóng to biểu đồ">⛶</button>
        </div>
      </div>

      <div style="position:relative;background:#050608">
        <div class="chart-ohlc" id="chartOhlc">Di chuột lên nến để xem OHLC</div>
        <div id="srLabelsLayer" style="position:absolute;left:0;top:0;bottom:26px;width:130px;pointer-events:none;z-index:4;overflow:hidden"></div>
        <div id="tv_chart_wrap" style="position:relative;height:365px;width:100%;background:#050608"></div>
      </div>

      <div id="subPanes">
        <div class="pane-lbl"><span>DI PRESSURE · +DI − −DI</span><span id="diValLbl">—</span></div>
        <div id="di_pane_wrap" style="height:88px;width:100%;background:#050608"></div>
        <div class="pane-lbl"><span>RSI MOMENTUM · (14)</span><span id="rsiValLbl">—</span></div>
        <div id="rsi_pane_wrap" style="height:80px;width:100%;background:#050608"></div>
      </div>

      <div class="bal-wrap">
        <div style="display:flex;justify-content:space-between;font-size:11.5px">
          <span class="sub">Cân bằng thân nến · 20 nến đóng</span>
          <b id="balTxt" style="font-variant-numeric:tabular-nums">—</b>
        </div>
        <div class="bal-bar"><div id="balFill" style="width:50%"></div></div>
      </div>
    </div>

    <!-- RIGHT SIDEBAR -->
    <div class="side">
      <div class="s-card">
        <div class="s-head"><span>Phân tích đa khung</span><span class="sub" id="sideSym">XAUUSD</span></div>
        <div class="mtf-verdict" id="mtfVerdict">Chưa có dữ liệu đồng thuận</div>
        <div id="mtfList"></div>
        <div class="sub" id="mtfMeta" style="text-align:center;margin-top:6px;font-size:11px">—</div>
      </div>

      <div class="s-card">
        <div class="s-head"><span>Bối cảnh biểu đồ</span><span class="chip ok" id="ctxBadge">MT5</span></div>
        <div class="s-kv"><span>Nguồn dữ liệu</span><b id="ctxSrc">Exness MT5</b></div>
        <div class="s-kv"><span>Nến đóng gần nhất</span><b id="ctxClose">—</b></div>
        <div class="s-kv"><span>Bid / Ask</span><b id="ctxBA">—</b></div>
        <div class="s-kv"><span>Spread (point)</span><b id="ctxSp">—</b></div>
        <div class="s-kv"><span>Tín hiệu trong nhật ký</span><b id="ctxSigs">—</b></div>
      </div>

      <div class="s-card">
        <div class="s-head"><span>Tick volume MT5</span><span class="chip warn" id="volBadge">—</span></div>
        <div class="s-kv"><span>Nến đóng gần nhất</span><b id="volLast">—</b></div>
        <div class="s-kv"><span>So với TB 20 nến</span><b id="volRatio">—</b></div>
        <div class="s-kv"><span>Đột biến gần nhất (VN)</span><b id="volSpike">—</b></div>
      </div>

      <div class="s-card">
        <div class="s-head"><span>Cấu trúc thị trường · SMC</span><span class="chip" id="smcBadge">—</span></div>
        <div class="s-kv"><span>Thiên hướng cấu trúc</span><b id="smcBias">—</b></div>
        <div class="s-kv"><span>Phá cấu trúc gần nhất</span><b id="smcBos">—</b></div>
        <div class="s-kv"><span>Đỉnh swing (60 nến)</span><b id="smcHi">—</b></div>
        <div class="s-kv"><span>Đáy swing (60 nến)</span><b id="smcLo">—</b></div>
        <div class="s-kv"><span>Kháng cự gần nhất</span><b id="smcRes" style="color:#facc15">—</b></div>
        <div class="s-kv"><span>Hỗ trợ gần nhất</span><b id="smcSup" style="color:#4ade80">—</b></div>
      </div>
    </div>
  </div>

  <div class="grid" id="kpis"></div>
  <div id="activePlan" style="margin-bottom:12px"></div>

  <div class="filters">
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
      <div class="seg" id="filterBtns">
        <button class="btn active" data-f="ALL" onclick="setFilter('ALL')">Tất cả</button>
        <button class="btn" data-f="VÀO LỆNH" onclick="setFilter('VÀO LỆNH')">🟢 VÀO LỆNH</button>
        <button class="btn" data-f="CÂN NHẮC" onclick="setFilter('CÂN NHẮC')">🟡 CÂN NHẮC</button>
        <button class="btn" data-f="BỎ QUA" onclick="setFilter('BỎ QUA')">🔴 BỎ QUA</button>
      </div>
      <div class="seg" id="tfFilterBtns" title="Chọn 1 hoặc nhiều khung để lọc danh sách (tổng KPI vẫn tính cả 4 khung)">
        <button class="btn active" data-stf="ALL" onclick="toggleSigTF('ALL')">4 khung</button>
        <button class="btn" data-stf="1" onclick="toggleSigTF('1')">M1</button>
        <button class="btn" data-stf="2" onclick="toggleSigTF('2')">M2</button>
        <button class="btn" data-stf="3" onclick="toggleSigTF('3')">M3</button>
        <button class="btn" data-stf="6" onclick="toggleSigTF('6')">M6</button>
      </div>
    </div>
    <div class="sub" id="lastSync">Tự cập nhật mỗi 15s</div>
  </div>

  <div id="list"></div>
</div>

<script src="https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"></script>
<script src="https://s3.tradingview.com/tv.js"></script>
<script>
let curFilter = 'ALL';
let selectedTFs = new Set(); // rỗng = hiển thị cả 4 khung (M1/M2/M3/M6); KPI luôn tính tổng đủ 4 khung
let curTF = '3';
let curSource = 'mt5';
let showInd = true;
let srMode = 'clean'; // 'clean' (4 mức chính) | 'full' (8 mức) | 'off'
let cachedData = null;
let h1BarsCache = [];
let lwSrLines = [];
let curSrLevels = [];
let lwChart = null;
let lwDiChart = null;
let lwRsiChart = null;
let lwCandle = null;
let lwVol = null;
let lwEmaF = null;
let lwEmaS = null;
let lwDiSer = null;
let lwRsiSer = null;
let lwLines = [];
let lwFittedKey = '';
let mt5Timer = null;
let mtfTimer = null;
let syncingRange = false;

function clearMt5Timer(){
  if(mt5Timer){ clearInterval(mt5Timer); mt5Timer = null; }
  if(mtfTimer){ clearInterval(mtfTimer); mtfTimer = null; }
}
function destroyLW(){
  if(lwChart){ try{ lwChart.remove(); }catch(e){} }
  if(lwDiChart){ try{ lwDiChart.remove(); }catch(e){} }
  if(lwRsiChart){ try{ lwRsiChart.remove(); }catch(e){} }
  lwChart = lwDiChart = lwRsiChart = lwCandle = lwVol = lwEmaF = lwEmaS = lwDiSer = lwRsiSer = null;
  lwLines = []; lwSrLines = []; curSrLevels = []; lwFittedKey = '';
  const sl = document.getElementById('srLabelsLayer'); if(sl) sl.innerHTML = '';
}
function toggleSR(){
  srMode = srMode === 'clean' ? 'full' : (srMode === 'full' ? 'off' : 'clean');
  const b = document.getElementById('srToggleBtn');
  if(b){
    b.classList.toggle('on', srMode !== 'off');
    b.textContent = srMode === 'clean' ? 'S/R: Gọn' : (srMode === 'full' ? 'S/R: Đủ' : 'S/R: Tắt');
  }
  if(curSource === 'mt5'){
    updatePriceLines();
    renderSRLeftLabels();
  }
}
function computeSRLevels(curBars){
  const src = (h1BarsCache && h1BarsCache.length >= 24) ? h1BarsCache : curBars;
  if(!src || src.length < 16) return [];
  const win = src.length >= 48 ? src.slice(-48, -24) : src.slice(0, Math.max(12, src.length - 6));
  const H = Math.max(...win.map(b => Number(b.high)));
  const L = Math.min(...win.map(b => Number(b.low)));
  const C = Number(win[win.length - 1].close);
  const P = (H + L + C) / 3.0;
  const R = Math.max(H - L, 1.0);
  const R1 = 2 * P - L;
  const S1 = 2 * P - H;
  const R2 = P + R;
  const S2 = P - R;
  const maLen = Math.min(30, src.length);
  const ma30 = src.slice(-maLen).reduce((a, b) => a + Number(b.close), 0) / maLen;
  const lastPx = Number((curBars[curBars.length - 1] || src[src.length - 1]).close);
  const out = [
    { key:'PDH', label:'PDH', price:H, color:'rgba(56,189,248,0.75)', text:'#041016', style:0, core:true },
    { key:'R2', label:'R2', price:R2, color:'rgba(245,197,66,0.55)', text:'#09090b', style:2, core:false },
    { key:'R1', label:'R1', price:R1, color:'rgba(132,204,22,0.55)', text:'#09090b', style:2, core:false },
    { key:'PIVOT', label:'PIVOT', price:P, color:'rgba(229,231,235,0.55)', text:'#09090b', style:3, core:true },
    { key:'MA30', label:'MA30', price:ma30, color:'rgba(249,115,22,0.72)', text:'#09090b', style:2, core:true },
    { key:'S1', label:'S1', price:S1, color:'rgba(132,204,22,0.55)', text:'#09090b', style:2, core:false },
    { key:'PDL', label:'PDL', price:L, color:'rgba(56,189,248,0.75)', text:'#041016', style:0, core:true },
    { key:'S2', label:'S2', price:S2, color:'rgba(245,197,66,0.55)', text:'#09090b', style:2, core:false },
  ];
  const above = out.filter(x => x.price > lastPx + 0.15).sort((a,b) => a.price - b.price);
  const below = out.filter(x => x.price < lastPx - 0.15).sort((a,b) => b.price - a.price);
  const re = document.getElementById('smcRes');
  const su = document.getElementById('smcSup');
  if(re) re.textContent = above.length ? `${above[0].label} ${above[0].price.toFixed(1)}` : 'Thoáng';
  if(su) su.textContent = below.length ? `${below[0].label} ${below[0].price.toFixed(1)}` : 'Thoáng';
  return out;
}
function renderSRLeftLabels(){
  const layer = document.getElementById('srLabelsLayer');
  if(!layer) return;
  // Chỉ hiện nhãn lề trái khi chọn chế độ "S/R: Đủ" — mặc định "Gọn" để biểu đồ thoáng mắt
  if(srMode !== 'full' || !lwCandle || !curSrLevels.length || curSource !== 'mt5'){ layer.innerHTML = ''; return; }
  const h = layer.clientHeight || 340;
  const placed = [];
  let html = '';
  const items = curSrLevels.map(lv => ({ ...lv, y: lwCandle.priceToCoordinate(lv.price) }))
    .filter(x => x.y !== null && x.y >= 22 && x.y <= h - 10)
    .sort((a, b) => a.y - b.y);
  for(const it of items){
    if(placed.some(py => Math.abs(py - it.y) < 20)) continue;
    placed.push(it.y);
    html += `<div style="position:absolute;left:4px;top:${Math.round(it.y - 8)}px;background:${it.color};color:${it.text};font-size:9px;font-weight:800;padding:1px 5px;border-radius:3px;line-height:1.3;white-space:nowrap">${it.label}</div>`;
  }
  layer.innerHTML = html;
}
async function pollH1ForSR(){
  if(curSource !== 'mt5') return;
  try{
    const r = await fetch('/api/mt5/candles?tf=60');
    if(!r.ok) return;
    const d = await r.json();
    if(Array.isArray(d.candles) && d.candles.length) h1BarsCache = d.candles;
  }catch(e){}
}
function toggleFS(){
  const el = document.getElementById('terminalCard');
  if(!el) return;
  if(!document.fullscreenElement){ el.requestFullscreen?.(); } else { document.exitFullscreen?.(); }
}
function toggleInd(){
  showInd = !showInd;
  const b = document.getElementById('indToggleBtn');
  if(b){ b.classList.toggle('on', showInd); b.textContent = showInd ? '✓ EMA/DI' : '☐ EMA/DI'; }
  if(curSource === 'mt5'){
    if(!showInd){
      if(lwEmaF) lwEmaF.setData([]);
      if(lwEmaS) lwEmaS.setData([]);
      if(lwCandle) lwCandle.setMarkers([]);
      const ic = document.getElementById('mt5IndChip');
      if(ic) ic.style.display = 'none';
    } else {
      pollMt5Candles();
    }
  }
}
function computeAutobotMT5(bars, vnOffset){
  const n = bars.length;
  if(n < 25) return null;
  const haO = [], haH = [], haL = [], haC = [];
  for(let i = 0; i < n; i++){
    const o = bars[i].open, h = bars[i].high, l = bars[i].low, c = bars[i].close;
    const hc = (o + h + l + c) / 4.0;
    const ho = i === 0 ? (o + c) / 2.0 : (haO[i-1] + haC[i-1]) / 2.0;
    haO.push(ho); haC.push(hc);
    haH.push(Math.max(h, ho, hc));
    haL.push(Math.min(l, ho, hc));
  }
  const calcEmaArr = (arr, len) => {
    const k = 2.0 / (len + 1.0);
    const out = [arr[0]];
    for(let i = 1; i < arr.length; i++) out.push(arr[i] * k + out[i-1] * (1.0 - k));
    return out;
  };
  const emaF = calcEmaArr(haC, 9);
  const emaS = calcEmaArr(haC, 21);
  // Wilder RMA DMI(12, 4)
  const aL = 1.0 / 12.0, aS = 1.0 / 4.0;
  let rTr = 0, rP = 0, rM = 0, rDx = 0;
  const pIs = [0], mIs = [0], adxs = [0];
  for(let i = 1; i < n; i++){
    const upM = bars[i].high - bars[i-1].high;
    const dnM = bars[i-1].low - bars[i].low;
    const pdm = (upM > dnM && upM > 0) ? upM : 0.0;
    const mdm = (dnM > upM && dnM > 0) ? dnM : 0.0;
    const tr = Math.max(bars[i].high - bars[i].low, Math.max(Math.abs(bars[i].high - bars[i-1].close), Math.abs(bars[i].low - bars[i-1].close)));
    if(i === 1){ rTr = tr; rP = pdm; rM = mdm; }
    else { rTr = aL * tr + (1 - aL) * rTr; rP = aL * pdm + (1 - aL) * rP; rM = aL * mdm + (1 - aL) * rM; }
    const pI = rTr > 0 ? 100.0 * rP / rTr : 0.0;
    const mI = rTr > 0 ? 100.0 * rM / rTr : 0.0;
    const dx = 100.0 * Math.abs(pI - mI) / ((pI + mI === 0) ? 1.0 : (pI + mI));
    rDx = i === 1 ? dx : aS * dx + (1 - aS) * rDx;
    pIs.push(pI); mIs.push(mI); adxs.push(rDx);
  }
  // Wilder RSI(14)
  const rsiArr = [50];
  let avgG = 0, avgL = 0;
  for(let i = 1; i < n; i++){
    const ch = bars[i].close - bars[i-1].close;
    const g = ch > 0 ? ch : 0, ls = ch < 0 ? -ch : 0;
    if(i <= 14){ avgG += g / 14; avgL += ls / 14; }
    else { avgG = (avgG * 13 + g) / 14; avgL = (avgL * 13 + ls) / 14; }
    const rs = avgL > 0 ? avgG / avgL : 99;
    rsiArr.push(100 - 100 / (1 + rs));
  }
  const sens = 20;
  const markers = [];
  let lastSigIdx = -99;
  for(let i = sens + 2; i < n - 1; i++){
    let hh = haH[i-1], ll = haL[i-1], hhP = haH[i-2], llP = haL[i-2];
    for(let k = 1; k <= sens; k++){
      if(haH[i-k] > hh) hh = haH[i-k];
      if(haL[i-k] < ll) ll = haL[i-k];
      if(haH[i-1-k] > hhP) hhP = haH[i-1-k];
      if(haL[i-1-k] < llP) llP = haL[i-1-k];
    }
    const rawBuy = (emaF[i] > emaS[i]) && (haC[i] > hh) && !(haC[i-1] > hhP);
    const rawSell = (emaF[i] < emaS[i]) && (haC[i] < ll) && !(haC[i-1] < llP);
    if(i - lastSigIdx < 3) continue;
    if(rawBuy && pIs[i] > mIs[i] && adxs[i] >= 20.0){
      lastSigIdx = i;
      markers.push({ time: Number(bars[i].time) + vnOffset, position:'belowBar', color:'#38bdf8', shape:'arrowUp', text:'MUA' });
    } else if(rawSell && mIs[i] > pIs[i] && adxs[i] >= 20.0){
      lastSigIdx = i;
      markers.push({ time: Number(bars[i].time) + vnOffset, position:'aboveBar', color:'#ef4444', shape:'arrowDown', text:'BÁN' });
    }
  }
  const emaFData = bars.map((b, i) => ({ time: Number(b.time) + vnOffset, value: emaF[i] }));
  const emaSData = bars.map((b, i) => ({ time: Number(b.time) + vnOffset, value: emaS[i] }));
  const diData = bars.map((b, i) => {
    const v = pIs[i] - mIs[i];
    return { time: Number(b.time) + vnOffset, value: Number(v.toFixed(2)), color: v >= 0 ? '#22c55e' : '#ef4444' };
  });
  const rsiData = bars.map((b, i) => {
    const v = rsiArr[i] - 50;
    return { time: Number(b.time) + vnOffset, value: Number(v.toFixed(2)), color: v >= 0 ? '#38bdf8' : '#f5c542' };
  });
  const last = n - 1;
  return {
    emaFData, emaSData, markers, diData, rsiData,
    trend: emaF[last] > emaS[last] ? 'TĂNG' : 'GIẢM',
    adx: adxs[last], pI: pIs[last], mI: mIs[last],
    diNet: pIs[last] - mIs[last], rsi: rsiArr[last]
  };
}
function updateSideAnalytics(bars, d, vnOffset){
  const n = bars.length;
  if(!n) return;
  const last = bars[n - 1], first = bars[0];
  const chgPct = first.open > 0 ? ((last.close - first.open) / first.open * 100) : 0;
  const bp = document.getElementById('liveBigPrice');
  if(bp) bp.textContent = Number(d.bid ?? last.close).toFixed(2);
  const ct = document.getElementById('chartChgTxt');
  if(ct) ct.innerHTML = `<span style="color:${chgPct>=0?'#4ade80':'#f87171'};font-weight:700">${chgPct>=0?'+':''}${chgPct.toFixed(2)}% trong chart</span>`;
  const hlc = document.getElementById('liveHLC');
  if(hlc) hlc.textContent = `H ${last.high.toFixed(2)}  L ${last.low.toFixed(2)}  C ${last.close.toFixed(2)}`;
  // Context card
  const cc = document.getElementById('ctxClose'); if(cc) cc.textContent = last.close.toFixed(2);
  const cba = document.getElementById('ctxBA'); if(cba) cba.textContent = (d.bid!=null && d.ask!=null) ? `${Number(d.bid).toFixed(2)} / ${Number(d.ask).toFixed(2)}` : '—';
  const csp = document.getElementById('ctxSp'); if(csp) csp.textContent = d.spread!=null ? `${d.spread}` : '—';
  const cs = document.getElementById('ctxSigs'); if(cs) cs.textContent = cachedData ? `${cachedData.stats.total}` : '—';
  // Candle balance (last 20 closed)
  const balSlice = bars.slice(-21, -1);
  let bullBody = 0, bearBody = 0;
  for(const b of balSlice){ const bd = Math.abs(b.close - b.open); if(b.close >= b.open) bullBody += bd; else bearBody += bd; }
  const totB = bullBody + bearBody || 1;
  const bullPct = Math.round(bullBody * 100 / totB);
  const bt = document.getElementById('balTxt'); if(bt) bt.textContent = `${bullPct}% tăng / ${100-bullPct}% giảm`;
  const bf = document.getElementById('balFill'); if(bf) bf.style.width = `${bullPct}%`;
  // Tick volume MT5
  const prev20 = bars.slice(-21, -1);
  const avgVol = prev20.length ? prev20.reduce((s,b)=>s+(b.volume||0),0)/prev20.length : 0;
  const lastVol = prev20.length ? (prev20[prev20.length-1].volume||0) : (last.volume||0);
  const vRatio = avgVol > 0 ? lastVol / avgVol : 0;
  let spikeBar = null;
  for(let i = Math.max(0, n - 40); i < n - 1; i++){ if(avgVol > 0 && (bars[i].volume||0) >= avgVol * 1.8) spikeBar = bars[i]; }
  const vb = document.getElementById('volBadge'); if(vb){ vb.className = 'chip ' + (vRatio>=1.2?'ok':(vRatio>=0.6?'warn':'')); vb.textContent = vRatio>=1.2?'Mạnh':'Có dữ liệu'; }
  const vl = document.getElementById('volLast'); if(vl) vl.textContent = `${lastVol} tick`;
  const vr = document.getElementById('volRatio'); if(vr) vr.textContent = `${vRatio.toFixed(2)}× · TB ${avgVol.toFixed(0)} tick`;
  const vs = document.getElementById('volSpike');
  if(vs){
    if(spikeBar){
      const dt = new Date((Number(spikeBar.time) + vnOffset) * 1000);
      vs.textContent = `${String(dt.getUTCHours()).padStart(2,'0')}:${String(dt.getUTCMinutes()).padStart(2,'0')} ${dt.getUTCDate()}/${dt.getUTCMonth()+1}`;
    } else vs.textContent = 'Không có';
  }
  // SMC Structure (last 60 bars)
  const smc = bars.slice(-60);
  const hi = Math.max(...smc.map(b=>b.high)), lo = Math.min(...smc.map(b=>b.low));
  const half = Math.floor(smc.length / 2);
  const h1 = Math.max(...smc.slice(0, half).map(b=>b.high)), l1 = Math.min(...smc.slice(0, half).map(b=>b.low));
  const h2 = Math.max(...smc.slice(half).map(b=>b.high)), l2 = Math.min(...smc.slice(half).map(b=>b.low));
  let bias = 'Sideway', bos = 'Trong biên độ';
  if(h2 > h1 && l2 > l1){ bias = 'Tăng (HH/HL)'; bos = `BOS tăng ${h1.toFixed(2)}`; }
  else if(h2 < h1 && l2 < l1){ bias = 'Giảm (LH/LL)'; bos = `BOS giảm ${l1.toFixed(2)}`; }
  else if(last.close > h1){ bias = 'Chuyển tăng'; bos = `CHoCH tăng ${h1.toFixed(2)}`; }
  else if(last.close < l1){ bias = 'Chuyển giảm'; bos = `CHoCH giảm ${l1.toFixed(2)}`; }
  const sb = document.getElementById('smcBadge'); if(sb){ sb.className = 'chip ' + (d.live?'ok':'warn'); sb.textContent = d.live?'Realtime':'Nến gần nhất'; }
  const sbi = document.getElementById('smcBias'); if(sbi) sbi.textContent = bias;
  const sbo = document.getElementById('smcBos'); if(sbo) sbo.textContent = bos;
  const shi = document.getElementById('smcHi'); if(shi) shi.textContent = hi.toFixed(2);
  const slo = document.getElementById('smcLo'); if(slo) slo.textContent = lo.toFixed(2);
}
async function pollMtf(){
  if(curSource !== 'mt5') return;
  try{
    const r = await fetch('/api/mt5/mtf');
    if(!r.ok) return;
    const d = await r.json();
    const mv = document.getElementById('mtfVerdict');
    if(mv){
      mv.textContent = d.verdict || '—';
      mv.style.color = d.up>=4 ? '#4ade80' : (d.down>=4 ? '#f87171' : '#fde68a');
    }
    const ml = document.getElementById('mtfList');
    if(ml && Array.isArray(d.items)){
      ml.innerHTML = d.items.map(it => {
        const sc = Number(it.score || 0);
        const w = Math.min(50, Math.abs(sc) / 2);
        const left = sc >= 0 ? 50 : (50 - w);
        const clr = sc >= 18 ? '#22c55e' : (sc <= -18 ? '#ef4444' : '#f5c542');
        const txt = it.state==='NONE' ? '—' : `${sc>=0?'+':''}${sc}`;
        return `<div class="mtf-row">
          <b style="color:${it.tf_raw===curTF?'#facc15':'#cbd5e1'}">${esc(it.tf)}</b>
          <div class="mtf-track"><div class="mtf-fill" style="left:${left}%;width:${w}%;background:${clr}"></div></div>
          <span style="text-align:right;font-variant-numeric:tabular-nums;color:${clr};font-weight:700">${txt}</span>
        </div>`;
      }).join('');
    }
    const mm = document.getElementById('mtfMeta');
    if(mm) mm.textContent = `Tăng ${d.up} · Giảm ${d.down} · Sideways ${d.flat} · Biên độ ${d.range_pct}%`;
  }catch(e){}
}
function updatePriceLines(){
  if(!lwCandle) return;
  for(const ln of lwLines){ try{ lwCandle.removePriceLine(ln); }catch(e){} }
  lwLines = [];
  for(const ln of lwSrLines){ try{ lwCandle.removePriceLine(ln); }catch(e){} }
  lwSrLines = [];
  // Draw S/R Pivot levels first (so ENTRY/SL/TP stand out on top)
  if(srMode !== 'off' && curSrLevels.length){
    const drawn = srMode === 'full' ? curSrLevels : curSrLevels.filter(lv => lv.core);
    for(const lv of drawn){
      lwSrLines.push(lwCandle.createPriceLine({
        price: Number(lv.price), color: lv.color,
        lineWidth: 1, lineStyle: lv.style,
        axisLabelVisible: true, title: lv.label
      }));
    }
  }
  const latest = (cachedData && cachedData.signals && cachedData.signals.length) ? cachedData.signals[0] : null;
  if(latest && latest.entry != null){
    const defs = [
      {price: latest.tp3, color:'#22c55e', title:'TP3', style:2},
      {price: latest.tp2, color:'#f5c542', title:'TP2', style:2},
      {price: latest.tp1, color:'#38bdf8', title:'TP1', style:2},
      {price: latest.entry, color:'#fef08a', title:'ENTRY', style:0},
      {price: latest.sl, color:'#ef4444', title:'SL', style:2},
    ];
    for(const d of defs){
      if(d.price == null) continue;
      lwLines.push(lwCandle.createPriceLine({
        price: Number(d.price), color: d.color,
        lineWidth: d.title==='ENTRY' ? 2 : 1,
        lineStyle: d.style, axisLabelVisible: true, title: d.title
      }));
    }
  }
  renderSRLeftLabels();
}
function ensureLWChart(){
  const box = document.getElementById('tv_chart_wrap');
  const diBox = document.getElementById('di_pane_wrap');
  const rsiBox = document.getElementById('rsi_pane_wrap');
  if(!box || typeof LightweightCharts === 'undefined') return false;
  if(lwChart) return true;
  const sp = document.getElementById('subPanes');
  if(sp) sp.style.display = 'block';
  box.innerHTML = '<div id="mt5_empty" style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;z-index:5;pointer-events:none;color:#9ca3af;font-size:13px;text-align:center;padding:20px"></div>';
  const baseOpt = {
    layout: { background:{ color:'#050608' }, textColor:'#9ca3af' },
    grid: { vertLines:{ color:'rgba(245,197,66,0.06)' }, horzLines:{ color:'rgba(245,197,66,0.06)' } },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
    rightPriceScale: { borderColor:'rgba(245,197,66,0.20)' },
    timeScale: { borderColor:'rgba(245,197,66,0.20)', timeVisible:true, secondsVisible:false }
  };
  lwChart = LightweightCharts.createChart(box, {
    ...baseOpt,
    width: box.clientWidth || 800, height: box.clientHeight || 365,
    watermark: { visible:true, fontSize:36, horzAlign:'center', vertAlign:'center', color:'rgba(245,197,66,0.035)', text:'AUTOBOT PRIME' },
    rightPriceScale: { borderColor:'rgba(245,197,66,0.20)', scaleMargins:{ top:0.08, bottom:0.16 } },
    localization: { priceFormatter: p => Number(p).toFixed(2) }
  });
  lwCandle = lwChart.addCandlestickSeries({
    upColor:'#f5c542', downColor:'#ef4444',
    borderUpColor:'#facc15', borderDownColor:'#ef4444',
    wickUpColor:'#facc15', wickDownColor:'#f87171'
  });
  lwVol = lwChart.addHistogramSeries({
    priceFormat:{ type:'volume' }, priceScaleId:'vol',
    lastValueVisible:false, priceLineVisible:false, color:'rgba(245,197,66,0.22)'
  });
  lwChart.priceScale('vol').applyOptions({ scaleMargins:{ top:0.86, bottom:0 } });
  lwEmaF = lwChart.addLineSeries({ color:'#38bdf8', lineWidth:1.6, priceLineVisible:false, lastValueVisible:false });
  lwEmaS = lwChart.addLineSeries({ color:'#fbbf24', lineWidth:1.8, priceLineVisible:false, lastValueVisible:false });
  // Crosshair OHLC HUD
  lwChart.subscribeCrosshairMove(param => {
    const el = document.getElementById('chartOhlc');
    if(!el || !param || !param.seriesData) return;
    const b = param.seriesData.get(lwCandle);
    const v = param.seriesData.get(lwVol);
    if(b && b.open != null){
      const pr = b.open > 0 ? ((b.close - b.open) / b.open * 100) : 0;
      el.innerHTML = `O <b>${b.open.toFixed(2)}</b>  H <b>${b.high.toFixed(2)}</b>  L <b>${b.low.toFixed(2)}</b>  C <b style="color:${b.close>=b.open?'#facc15':'#f87171'}">${b.close.toFixed(2)}</b> · Áp lực ${pr>=0?'+':''}${pr.toFixed(3)}%` + (v && v.value!=null ? ` · ${v.value} tick` : '');
    }
  });
  // Sub-pane 1: DI Pressure
  if(diBox){
    diBox.innerHTML = '';
    lwDiChart = LightweightCharts.createChart(diBox, {
      ...baseOpt, width: diBox.clientWidth || 800, height: 88,
      timeScale: { visible:false }
    });
    lwDiSer = lwDiChart.addHistogramSeries({ priceLineVisible:false, lastValueVisible:true });
  }
  // Sub-pane 2: RSI Momentum
  if(rsiBox){
    rsiBox.innerHTML = '';
    lwRsiChart = LightweightCharts.createChart(rsiBox, {
      ...baseOpt, width: rsiBox.clientWidth || 800, height: 80
    });
    lwRsiSer = lwRsiChart.addHistogramSeries({ priceLineVisible:false, lastValueVisible:true });
  }
  // Sync X-axis zoom/scroll across all 3 panes
  const syncFrom = (src, targets) => {
    src.timeScale().subscribeVisibleLogicalRangeChange(r => {
      if(syncingRange || !r) return;
      syncingRange = true;
      for(const t of targets){ if(t) try{ t.timeScale().setVisibleLogicalRange(r); }catch(e){} }
      syncingRange = false;
      renderSRLeftLabels();
    });
  };
  syncFrom(lwChart, [lwDiChart, lwRsiChart]);
  if(lwDiChart) syncFrom(lwDiChart, [lwChart, lwRsiChart]);
  if(lwRsiChart) syncFrom(lwRsiChart, [lwChart, lwDiChart]);
  window.addEventListener('resize', ()=>{
    const w = box.clientWidth || 800;
    if(lwChart) lwChart.applyOptions({ width: w });
    if(lwDiChart) lwDiChart.applyOptions({ width: w });
    if(lwRsiChart) lwRsiChart.applyOptions({ width: w });
  });
  return true;
}
async function pollMt5Candles(){
  if(curSource !== 'mt5') return;
  try{
    const r = await fetch('/api/mt5/candles?tf=' + encodeURIComponent(curTF));
    if(r.status === 401) return;
    const d = await r.json();
    const chip = document.getElementById('mt5StatusChip');
    const sc = document.getElementById('chartSymChip');
    const ss = document.getElementById('sideSym');
    const emptyEl = document.getElementById('mt5_empty');
    if(sc) sc.textContent = d.symbol || 'XAUUSD';
    if(ss) ss.textContent = d.symbol || 'XAUUSD';
    if(chip){
      if(d.live){ chip.className = 'chip ok'; chip.textContent = '● MT5 LIVE · ' + d.updated_vn; }
      else if(d.updated_vn){ chip.className = 'chip warn'; chip.textContent = '○ MT5 Offline · ' + d.updated_vn; }
      else { chip.className = 'chip warn'; chip.textContent = '⏳ MT5 chờ kết nối'; }
    }
    if(!ensureLWChart()) return;
    const bars = Array.isArray(d.candles) ? d.candles : [];
    if(!bars.length){
      if(emptyEl){
        emptyEl.style.display = 'flex';
        emptyEl.innerHTML = '<div style="font-size:28px">📡</div><b style="color:#fde68a">Chưa nhận được nến Exness MT5 (M' + esc(curTF) + ')</b><span>Hãy mở Exness MT5 và chạy <code>start_mt5_feed.bat</code> — hoặc bấm <b>TV</b> để xem tạm.</span>';
      }
      return;
    }
    if(emptyEl) emptyEl.style.display = 'none';
    const vnOffset = 7 * 3600;
    const cData = bars.map(b => ({ time: Number(b.time) + vnOffset, open: b.open, high: b.high, low: b.low, close: b.close }));
    const vData = bars.map(b => ({
      time: Number(b.time) + vnOffset, value: b.volume || 0,
      color: b.close >= b.open ? 'rgba(245,197,66,0.28)' : 'rgba(239,68,68,0.28)'
    }));
    lwCandle.setData(cData);
    lwVol.setData(vData);
    const ind = computeAutobotMT5(bars, vnOffset);
    const ic = document.getElementById('mt5IndChip');
    if(ind){
      if(lwDiSer) lwDiSer.setData(ind.diData);
      if(lwRsiSer) lwRsiSer.setData(ind.rsiData);
      const dl = document.getElementById('diValLbl');
      if(dl){ dl.style.color = ind.diNet>=0?'#4ade80':'#f87171'; dl.textContent = `${ind.diNet>=0?'+':''}${ind.diNet.toFixed(1)} · ${ind.diNet>=0?'BUYING PRESSURE':'SELLING PRESSURE'}`; }
      const rl = document.getElementById('rsiValLbl');
      if(rl){ rl.style.color = ind.rsi>=50?'#38bdf8':'#facc15'; rl.textContent = `RSI ${ind.rsi.toFixed(1)} · ${ind.rsi>=70?'QUÁ MUA':(ind.rsi<=30?'QUÁ BÁN':(ind.rsi>=50?'BULLISH':'BEARISH'))}`; }
      if(showInd){
        lwEmaF.setData(ind.emaFData);
        lwEmaS.setData(ind.emaSData);
        lwCandle.setMarkers(ind.markers);
        if(ic){
          ic.style.display = 'inline-flex';
          ic.className = 'chip ' + (ind.trend==='TĂNG' ? 'ok' : 'warn');
          ic.textContent = `${ind.trend==='TĂNG'?'↗':'↘'} ${ind.trend} · ADX ${ind.adx.toFixed(1)}`;
        }
      } else {
        lwEmaF.setData([]); lwEmaS.setData([]); lwCandle.setMarkers([]);
        if(ic) ic.style.display = 'none';
      }
    }
    updateSideAnalytics(bars, d, vnOffset);
    curSrLevels = computeSRLevels(bars);
    updatePriceLines();
    if(lwFittedKey !== (d.symbol + ':' + curTF) || cData.length < 40){
      const vis = Math.min(cData.length, 130);
      const rng = { from: Math.max(0, cData.length - vis), to: cData.length + 6 };
      lwChart.timeScale().setVisibleLogicalRange(rng);
      if(lwDiChart) lwDiChart.timeScale().setVisibleLogicalRange(rng);
      if(lwRsiChart) lwRsiChart.timeScale().setVisibleLogicalRange(rng);
      if(cData.length >= 40) lwFittedKey = d.symbol + ':' + curTF;
    }
  }catch(e){}
}
function mountChart(tf){
  clearMt5Timer();
  const box = document.getElementById('tv_chart_wrap');
  if(!box) return;
  const chip = document.getElementById('mt5StatusChip');
  const sc = document.getElementById('chartSymChip');
  const sp = document.getElementById('subPanes');
  const ohlc = document.getElementById('chartOhlc');
  if(curSource === 'mt5'){
    if(sp) sp.style.display = 'block';
    if(ohlc) ohlc.style.display = 'block';
    if(typeof LightweightCharts === 'undefined'){
      box.innerHTML = '<div style="display:grid;place-items:center;height:100%;color:#f87171;font-size:13px">Không tải được Lightweight Charts — bấm TV để xem tạm.</div>';
      return;
    }
    ensureLWChart();
    pollH1ForSR();
    pollMt5Candles();
    pollMtf();
    mt5Timer = setInterval(pollMt5Candles, 2000);
    mtfTimer = setInterval(()=>{ pollMtf(); pollH1ForSR(); }, 6000);
    return;
  }
  destroyLW();
  if(sp) sp.style.display = 'none';
  if(ohlc) ohlc.style.display = 'none';
  if(sc) sc.textContent = 'OANDA:XAUUSD';
  if(chip){ chip.className = 'chip'; chip.textContent = 'TradingView Embed'; }
  const ic = document.getElementById('mt5IndChip');
  if(ic) ic.style.display = 'none';
  if(typeof TradingView === 'undefined') return;
  box.innerHTML = '<div id="tv_chart_inner" style="height:100%;width:100%"></div>';
  new TradingView.widget({
    autosize: true, symbol: 'OANDA:XAUUSD', interval: tf, timezone: 'Asia/Ho_Chi_Minh',
    theme: 'dark', style: '1', locale: 'vi_VN', enable_publishing: false,
    hide_side_toolbar: false, allow_symbol_change: true, container_id: 'tv_chart_inner'
  });
}
function setSource(src){
  curSource = src;
  document.querySelectorAll('#srcBtns .btn').forEach(b=>b.classList.toggle('active', b.dataset.src===src));
  mountChart(curTF);
}
function setTF(tf){
  curTF = tf;
  document.querySelectorAll('#tfBtns .btn').forEach(b=>b.classList.toggle('active', b.dataset.tf===tf));
  if(curSource === 'mt5'){
    lwFittedKey = '';
    pollMt5Candles();
  } else {
    mountChart(tf);
  }
}

function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function setFilter(f){
  curFilter = f;
  document.querySelectorAll('#filterBtns .btn').forEach(b=>b.classList.toggle('active', b.dataset.f===f));
  render();
}
function toggleSigTF(tf){
  if(tf === 'ALL'){
    selectedTFs.clear();
  } else {
    if(selectedTFs.has(tf)) selectedTFs.delete(tf);
    else selectedTFs.add(tf);
  }
  const showAll = selectedTFs.size === 0;
  document.querySelectorAll('#tfFilterBtns .btn').forEach(b=>{
    const v = b.dataset.stf;
    b.classList.toggle('active', v === 'ALL' ? showAll : selectedTFs.has(v));
  });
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
  const isPg = cachedData.storage === 'postgres';
  document.getElementById('adminBtn').style.display = cachedData.is_admin ? 'inline-flex' : 'none';
  const kn = document.getElementById('keyStorageNote');
  if(kn) kn.textContent = isPg ? 'Đã kết nối Postgres — key lưu vĩnh viễn.' : 'Chưa gắn DATABASE_URL — key lưu file tạm (reset khi redeploy).';
  document.getElementById('subtitle').innerHTML =
    `<span class="chip blue">🤖 ${esc(cachedData.model)}</span>` +
    `<span class="chip">${st.ml_ready ? 'ML + AGENTS' : 'AGENTS_PURE'}</span>` +
    `<span class="chip ${isPg?'ok':'warn'}">${isPg?'🗄️ Postgres (vĩnh viễn)':'⚠️ File tạm'}</span>` +
    `<span class="chip">${esc(expLabel)}</span>`;
  const nb = document.getElementById('newsBanner');
  if(nw.in_window){
    const w = nw.minutes_away>=0 ? `sau ${nw.minutes_away} phút` : `đã ra ${Math.abs(nw.minutes_away)} phút trước`;
    nb.innerHTML = `<div class="banner danger">⚠️ <b>Đang trong vùng TIN ĐỎ USD:</b> ${esc(nw.title)} (${w})</div>`;
  } else if(nw.title){
    const h = Math.abs(nw.minutes_away);
    const w = nw.minutes_away>=0 ? `sau ${h}p` : `cách đây ${h}p`;
    nb.innerHTML = `<div class="banner">📰 <span>Tin đỏ USD gần nhất: <b>${esc(nw.title)}</b> (${w}) — Ngoài vùng ±45p.</span></div>`;
  } else {
    nb.innerHTML = '';
  }
  const pctML = Math.min(100, Math.round(st.outcomes * 100 / 40));
  document.getElementById('kpis').innerHTML = `
    <div class="kpi" style="--accent:var(--blue)"><div class="lbl">Tổng tín hiệu</div><div class="val">${st.total}</div><div class="hint">Tính đủ 4 khung (M1/M2/M3/M6)</div></div>
    <div class="kpi" style="--accent:var(--green)"><div class="lbl">VÀO LỆNH</div><div class="val" style="color:var(--green)">${st.enter}</div><div class="hint">Điểm ≥ 74%</div></div>
    <div class="kpi" style="--accent:var(--amber)"><div class="lbl">CÂN NHẮC</div><div class="val" style="color:var(--amber)">${st.watch}</div><div class="hint">68% – 73.9%</div></div>
    <div class="kpi" style="--accent:var(--red)"><div class="lbl">BỎ QUA</div><div class="val" style="color:var(--red)">${st.skip}</div><div class="hint">Điểm &lt; 68%</div></div>
    <div class="kpi" style="--accent:var(--gold)"><div class="lbl">Winrate TP1</div><div class="val" style="color:#fde68a">${st.winrate===null?'—':st.winrate+'%'}</div><div class="hint">${st.wins} TP1 / ${st.losses} SL</div></div>
    <div class="kpi" style="--accent:var(--violet)"><div class="lbl">Tiến độ ML</div><div class="val">${st.outcomes}<span style="font-size:15px;color:var(--muted)">/40</span></div><div class="bar"><div style="width:${pctML}%"></div></div></div>
  `;
  if(curSource === 'mt5') updatePriceLines();
  const normTF = v => String(v ?? '').trim().replace(/^M/i, '');
  const items = cachedData.signals.filter(s => {
    const okDec = (curFilter === 'ALL' || s.decision === curFilter);
    const okTF = (selectedTFs.size === 0 || selectedTFs.has(normTF(s.timeframe)));
    return okDec && okTF;
  });
  const ls = document.getElementById('lastSync');
  if(ls && cachedData.signals){
    const tfTxt = selectedTFs.size === 0 ? '4 khung' : [...selectedTFs].sort((a,b)=>Number(a)-Number(b)).map(x=>'M'+x).join(' + ');
    ls.textContent = `Hiện ${items.length}/${cachedData.signals.length} kèo (${tfTxt}) · Cập nhật ${new Date().toLocaleTimeString('vi-VN')}`;
  }
  const el = document.getElementById('list');
  const ap = document.getElementById('activePlan');
  const latest = (cachedData.signals && cachedData.signals.length) ? cachedData.signals[0] : null;
  if(ap){
    if(latest && latest.entry != null && latest.sl != null && latest.tp1 != null){
      const entN = Number(latest.entry);
      const levels = [
        {k:'TP3', v:latest.tp3, c:'#22c55e'},
        {k:'TP2', v:latest.tp2, c:'#f59e0b'},
        {k:'TP1', v:latest.tp1, c:'#38bdf8'},
        {k:'ENTRY', v:latest.entry, c:'#fde68a'},
        {k:'SL', v:latest.sl, c:'#ef4444'},
      ].filter(x=>x.v!=null);
      const nums = levels.map(x=>Number(x.v));
      const mn = Math.min(...nums), mx = Math.max(...nums), span = Math.max(mx-mn, 0.01);
      const barHtml = levels.map(x=>{
        const vN = Number(x.v);
        const p = Math.round((vN-mn)*100/span);
        const dTxt = x.k==='ENTRY' ? 'Mốc vào' : ((vN-entN>=0?'+':'') + (vN-entN).toFixed(2) + '$');
        return `<div style="display:grid;grid-template-columns:54px 1fr 82px 62px;gap:8px;align-items:center;font-size:12px">
          <b style="color:${x.c}">${x.k}</b>
          <div style="height:8px;background:rgba(6,9,15,.8);border-radius:99px;position:relative;border:1px solid var(--line)">
            <div style="position:absolute;left:${Math.max(2,Math.min(98,p))}%;top:-2px;width:11px;height:11px;border-radius:50%;background:${x.c};box-shadow:0 0 10px ${x.c};transform:translateX(-50%)"></div>
          </div>
          <span style="text-align:right;font-variant-numeric:tabular-nums"><b>${esc(x.v)}</b></span>
          <span style="text-align:right;font-size:11px;color:var(--muted);font-variant-numeric:tabular-nums">${dTxt}</span>
        </div>`;
      }).join('');
      const dc = latest.decision==='VÀO LỆNH'?'enter':(latest.decision==='CÂN NHẮC'?'watch':'skip');
      ap.innerHTML = `<div style="background:rgba(6,9,15,.60);border:1px solid var(--line-hi);border-radius:12px;padding:12px 14px">
        <div class="sig-top" style="margin-bottom:9px">
          <div style="font-size:13px;font-weight:700">🎯 Kế hoạch R:R lệnh mới nhất · <span style="color:#fde68a">${esc(latest.event)} ${esc(latest.symbol)} M${esc(latest.timeframe)}</span></div>
          <span class="pill ${dc}">${esc(latest.decision)} · ${latest.score}%</span>
        </div>
        <div style="display:grid;gap:7px">${barHtml}</div>
      </div>`;
    } else {
      ap.innerHTML = `<div class="sub" style="padding:8px 4px">🎯 Chưa có lệnh mới nào để vẽ thước <b>Entry / SL / TP1 / TP2 / TP3</b> — sẽ tự hiện ngay khi TradingView bắn tín hiệu.</div>`;
    }
  }
  if(!items.length){
    el.innerHTML = `<div class="empty"><span class="ic">📡</span><b style="color:var(--txt);display:block;margin-bottom:4px">Không có tín hiệu khớp bộ lọc hiện tại</b><span class="sub">Khi có kèo khớp bộ lọc trên M1 / M2 / M3 / M6, 3-Agent AI sẽ tự phân tích và hiển thị tại đây.</span></div>`;
    return;
  }
  el.innerHTML = items.map(s => {
    const dc = s.decision==='VÀO LỆNH'?'enter':(s.decision==='CÂN NHẮC'?'watch':'skip');
    const rc = dc==='enter'?'#22c55e':(dc==='watch'?'#f59e0b':'#ef4444');
    const sc = s.event==='BUY'?'side-buy':'side-sell';
    const hasAg = s.bull || s.bear || s.judge;
    const pctNum = Math.max(0, Math.min(100, Number(s.score||0)));
    const regP = s.reg_view ? Math.max(0, Math.min(100, Number(s.reg_view.win_pct||0))) : 0;
    const haP = s.ha_view ? Math.max(0, Math.min(100, Number(s.ha_view.win_pct||0))) : 0;
    const outBadge = s.outcome==='TP1'
      ? `<span class="pill enter">✅ ĐÃ CHỐT TP1</span>`
      : (s.outcome==='SL' ? `<span class="pill skip">❌ DÍNH SL</span>` : (cachedData.is_admin ? `
          <div style="display:flex;gap:6px;flex-wrap:wrap">
            <button class="btn btn-tp" onclick="markOutcome('${esc(s.signal_id)}',true)">✅ Chạm TP1</button>
            <button class="btn btn-sl" onclick="markOutcome('${esc(s.signal_id)}',false)">❌ Dính SL</button>
          </div>
        ` : `<span class="sub">⏳ Đang theo dõi</span>`));
    return `
      <div class="sig st-${dc}">
        <div class="sig-top">
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
            <span class="pill ${dc}">${esc(s.decision)}</span>
            <span class="pill ${sc}">${esc(s.event)} ${esc(s.symbol)} M${esc(s.timeframe)}</span>
            <span class="sub">${esc(s.ts_vn)} VN · <code>${esc(s.engine)}</code></span>
          </div>
          <div class="ring" style="--rc:${rc};--pct:${pctNum}"><span>${s.score}%</span></div>
        </div>
        <div class="levels">
          <div class="lv lv-entry"><span>Entry</span><b>${esc(s.entry)}</b></div>
          <div class="lv lv-sl"><span>SL</span><b>${esc(s.sl??'—')}</b></div>
          <div class="lv lv-tp"><span>TP1</span><b>${esc(s.tp1??'—')}</b></div>
          <div class="lv lv-tp"><span>TP2</span><b>${esc(s.tp2??'—')}</b></div>
          <div class="lv lv-tp"><span>TP3</span><b>${esc(s.tp3??'—')}</b></div>
          <div class="lv"><span>ADX</span><b>${esc(s.adx??'—')}</b></div>
          <div class="lv"><span>RSI</span><b>${esc(s.rsi??'—')}</b></div>
        </div>
        ${(s.reg_view || s.ha_view) ? `<div class="dual">
          <div class="dv-box">
            <div class="dv-head" style="color:#7dd3fc"><span>Nến thường</span><span>${s.reg_view ? s.reg_view.win_pct+'%' : '—'}</span></div>
            <div class="dv-bar"><div style="width:${regP}%;background:linear-gradient(90deg,#0284c7,#38bdf8)"></div></div>
            <div class="dv-txt">${s.reg_view ? esc(s.reg_view.reason) : '—'}</div>
          </div>
          <div class="dv-box">
            <div class="dv-head" style="color:#fde68a"><span>Nến HA</span><span>${s.ha_view ? s.ha_view.win_pct+'%' : '—'}</span></div>
            <div class="dv-bar"><div style="width:${haP}%;background:linear-gradient(90deg,#d97706,#f5c542)"></div></div>
            <div class="dv-txt">${s.ha_view ? esc(s.ha_view.reason) : '—'}</div>
          </div>
        </div>` : ''}
        ${hasAg ? `<div class="agents">
          <div class="ag-row ag-bull">🟢 <b>Bull:</b> ${esc(s.bull)}</div>
          <div class="ag-row ag-bear">🔴 <b>Bear:</b> ${esc(s.bear)}</div>
          <div class="ag-row ag-judge">⚖️ <b>Trọng tài:</b> ${esc(s.judge)}</div>
        </div>` : ''}
        <div class="actions">${outBadge}<span class="sub" style="font-variant-numeric:tabular-nums">ID: ${esc(s.signal_id)}</span></div>
        ${(s.reasons&&s.reasons.length)?`<details><summary>Xem chỉ số, PA 30 nến &amp; mô hình (${s.reasons.length})</summary><ul>${s.reasons.map(r=>`<li>${esc(r)}</li>`).join('')}</ul></details>`:''}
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
  body{
    margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;padding:18px;
    font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#eef2f9;
    background:
      radial-gradient(640px 360px at 20% 15%,rgba(245,197,66,.13),transparent 62%),
      radial-gradient(600px 340px at 80% 85%,rgba(56,189,248,.13),transparent 62%),
      #06090f;
  }
  .card{
    width:100%;max-width:410px;border-radius:20px;padding:32px 26px;
    background:linear-gradient(180deg,rgba(20,28,43,.94),rgba(11,16,26,.94));
    border:1px solid rgba(148,163,184,.22);
    box-shadow:0 24px 64px rgba(0,0,0,.55),inset 0 1px 0 rgba(255,255,255,.07);
  }
  .logo{
    width:52px;height:52px;margin:0 auto 12px;border-radius:15px;display:grid;place-items:center;font-size:24px;
    background:linear-gradient(135deg,rgba(245,197,66,.22),rgba(56,189,248,.16));
    border:1px solid rgba(245,197,66,.42);box-shadow:0 0 28px rgba(245,197,66,.18);
  }
  h1{margin:0 0 6px;font-size:22px;text-align:center;font-weight:800;background:linear-gradient(90deg,#fde68a,#f5c542,#38bdf8);-webkit-background-clip:text;color:transparent}
  p{margin:0 0 20px;font-size:13px;color:#8a9bb5;text-align:center;line-height:1.45}
  .tabs{display:grid;grid-template-columns:1fr 1fr;gap:6px;padding:4px;border-radius:11px;background:rgba(6,9,15,.72);border:1px solid rgba(148,163,184,.14);margin-bottom:18px}
  .tab{background:transparent;border:1px solid transparent;color:#8a9bb5;padding:9px;border-radius:8px;font-size:13px;font-weight:700;cursor:pointer;transition:all .15s}
  .tab.active{background:rgba(56,189,248,.18);border-color:rgba(56,189,248,.48);color:#e0f2fe}
  input{width:100%;background:rgba(6,9,15,.78);border:1px solid rgba(148,163,184,.2);color:#eef2f9;padding:12px 14px;border-radius:11px;font-size:14px;margin-bottom:11px;outline:none;transition:border-color .15s,box-shadow .15s}
  input:focus{border-color:#38bdf8;box-shadow:0 0 0 3px rgba(56,189,248,.14)}
  .btn-main{width:100%;background:linear-gradient(90deg,#f5c542,#38bdf8,#22c55e);color:#041016;font-weight:800;border:none;border-radius:11px;padding:13px;font-size:14px;cursor:pointer;margin-top:4px;box-shadow:0 8px 24px rgba(56,189,248,.22);transition:transform .15s,opacity .15s}
  .btn-main:hover{transform:translateY(-1px);opacity:.95}
  .err{color:#f87171;font-size:12px;margin-top:11px;text-align:center;min-height:18px}
  .ok{color:#4ade80;font-size:12px;margin-top:11px;text-align:center}
  .pane{display:none}.pane.active{display:block}
</style>
</head>
<body>
<div class="card">
  <div class="logo">⚡</div>
  <h1>AUTOBOT PRIME AI</h1>
  <p>Nền tảng phân tích XAUUSD đa Agent<br/>Nến thường · Heikin Ashi · PA 30 nến</p>
  <div class="tabs">
    <button class="tab active" onclick="showTab('login',this)">Đăng nhập</button>
    <button class="tab" onclick="showTab('reg',this)">Đăng ký</button>
  </div>

  <form id="pane-login" class="pane active" onsubmit="doAccLogin(event)">
    <input id="liEmail" type="text" placeholder="Email hoặc tên tài khoản" autofocus required/>
    <input id="liPass" type="password" placeholder="Mật khẩu" required/>
    <button class="btn-main" type="submit">Đăng nhập Dashboard</button>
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
  body{
    margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;padding:18px;
    font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#eef2f9;
    background:
      radial-gradient(620px 360px at 50% 20%,rgba(245,197,66,.12),transparent 65%),
      #06090f;
  }
  .card{
    width:100%;max-width:420px;border-radius:20px;padding:32px 26px;text-align:center;
    background:linear-gradient(180deg,rgba(20,28,43,.94),rgba(11,16,26,.94));
    border:1px solid rgba(148,163,184,.22);
    box-shadow:0 24px 64px rgba(0,0,0,.55),inset 0 1px 0 rgba(255,255,255,.07);
  }
  h1{margin:0 0 8px;font-size:20px;color:#fde68a}
  p{margin:0 0 20px;font-size:13px;color:#8a9bb5;line-height:1.5}
  input{width:100%;background:rgba(6,9,15,.78);border:1px solid rgba(148,163,184,.2);color:#eef2f9;padding:12px 14px;border-radius:11px;font-size:14px;margin-bottom:11px;outline:none}
  input:focus{border-color:#f5c542;box-shadow:0 0 0 3px rgba(245,197,66,.15)}
  .btn-main{width:100%;background:linear-gradient(90deg,#f5c542,#38bdf8);color:#041016;font-weight:800;border:none;border-radius:11px;padding:13px;font-size:14px;cursor:pointer}
  .btn-out{margin-top:12px;background:transparent;border:1px solid rgba(148,163,184,.24);color:#8a9bb5;padding:8px 16px;border-radius:9px;cursor:pointer;font-size:13px}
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


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    logged_in, active, _, _, _ = _get_auth_identity(request)
    if not logged_in:
        return LOGIN_HTML
    if not active:
        return LOCKED_HTML
    return DASHBOARD_HTML
