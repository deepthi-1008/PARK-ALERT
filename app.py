import os
import re
import sys
import cv2
import numpy as np
import time
import hmac
import hashlib
import secrets
import html as html_lib
import logging
import sqlite3
import threading
import subprocess
import atexit
from contextlib import closing
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from flask import Flask, render_template, request, redirect, url_for, Response, jsonify, abort, session, has_request_context
from dotenv import load_dotenv

from core.tracker import ZoneTracker
from core.plate_reader import PlateReader, CONFUSION_PAIRS
from services.email_service import (
    send_warning_email,
    send_penalty_notice_email,
    send_reminder_email,
    send_paid_challan_email,
    send_officer_alert_email,
    build_upi_uri,
    _make_upi_qr_png,
    UPI_VPA,
)

try:
    import razorpay
except ImportError:  # app still starts; payment routes report the missing package
    razorpay = None

load_dotenv()

# --------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------- #
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("park_alert.app")

# --------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "database", "no_parking.db")
EVIDENCE_DIR = os.path.join(BASE_DIR, "static", "evidence")
os.makedirs(EVIDENCE_DIR, exist_ok=True)

# Dwell time at which ANPR runs and the warning email is dispatched (unchanged).
DWELL_OCR_TRIGGER_SECONDS = 20.0

# Live MJPEG stream quality (display only; ANPR and evidence use the native frame).
STREAM_JPEG_QUALITY = 85

# Dwell time at which a violation row appears in the UI table (unchanged).
VIOLATION_THRESHOLD_SECONDS = 30

# Incremental fine: 500 at 30-39s, +200 per further 10-second block.
BASE_FINE = 500.0
FINE_STEP_PER_10S = 200.0

# Unreadable-plate diagnostics (officer alerts). Calibrate on the deployed camera.
DARK_MEAN_THRESHOLD = 60.0      # mean grey level of the crop below this -> LOW_LIGHT_OR_GLARE
GLARE_MEAN_THRESHOLD = 210.0    # mean grey level above this -> LOW_LIGHT_OR_GLARE
BLUR_LAPLACIAN_VAR = 60.0       # Laplacian variance below this -> MOTION_BLUR_OR_ANGLE

# Raise officer alerts/notifications when the crop shows blur, glare/low-light,
# a low-confidence partial plate match, or a confirmed missing plate with empty OCR.
REASON_UNREGISTERED = "PLATE_UNREGISTERED"
ALERT_DIAGNOSTICS = ("MOTION_BLUR_OR_ANGLE", "LOW_LIGHT_OR_GLARE", "PLATE_PARTIAL_OR_LOW_CONFIDENCE", REASON_UNREGISTERED)

AUTO_EMAIL_ON_LOW_CONFIDENCE = True
# True: a registry match found only at low confidence goes to the Blurry Plate Number queue for an
# officer to verify, and no e-mail is sent automatically. False: it is treated as a match and the
# warning e-mail is sent (AUTO_EMAIL_ON_LOW_CONFIDENCE applies).
LOW_CONFIDENCE_TO_BLURRY = False

# Razorpay test-mode credentials. Read from .env; the placeholders below are
# only defaults so the app starts. Real keys never belong in source code.
RAZORPAY_KEY_ID = os.getenv("RAZORPAY_KEY_ID", "rzp_test_YourKeyHere")
RAZORPAY_KEY_SECRET = os.getenv("RAZORPAY_KEY_SECRET", "YourKeySecretHere")
RAZORPAY_WEBHOOK_SECRET = os.getenv("RAZORPAY_WEBHOOK_SECRET", "")
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "http://127.0.0.1:5000").rstrip("/")
# Test-only switch for /pay_fine. Keep it off in production.
PAYMENT_SIMULATION = os.getenv("PAYMENT_SIMULATION", "0") == "1"

# Public access through ngrok (optional). With USE_NGROK=1 the server opens an
# HTTPS tunnel at startup and sets PUBLIC_BASE_URL to the tunnel address.
USE_NGROK = os.getenv("USE_NGROK", "0") == "1"
NGROK_AUTHTOKEN = os.getenv("NGROK_AUTHTOKEN", "")
NGROK_DOMAIN = os.getenv("NGROK_DOMAIN", "")  # optional reserved domain from the ngrok dashboard
# Path to ngrok.exe / ngrok. Defaults to ngrok.exe next to app.py, then to PATH.
NGROK_PATH = os.getenv("NGROK_PATH", "") or (
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "ngrok.exe")
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ngrok.exe"))
    else "ngrok"
)
# 0 (default) = open the tunnel once and keep it. >0 = watchdog interval, minimum 60s.
NGROK_WATCHDOG_SECONDS = int(os.getenv("NGROK_WATCHDOG_SECONDS", "0"))

# Signs per-challan payment links. Without it, a random secret is used and
# links from earlier emails stop working after a restart.
PAY_LINK_SECRET = os.getenv("PAY_LINK_SECRET", "") or secrets.token_hex(32)
if not os.getenv("PAY_LINK_SECRET"):
    logger.warning("PAY_LINK_SECRET is not set in .env. Payment links from earlier emails will stop working after this restart.")

# Simulation only. When True, requests that arrive through the public tunnel
# may skip the payment token too. Leave it False on any public URL: otherwise
# anyone on the internet can mark any challan PAID.
SIMULATION_ALLOW_UNSIGNED_PUBLIC = os.getenv("SIMULATION_ALLOW_UNSIGNED_PUBLIC", "0") == "1"

_rzp_client = None


def _should_alert_unresolved(diag: str, candidates, plate_text) -> bool:
    clean_plate = str(plate_text or "").strip().upper()
    empty_ocr = (not candidates) or clean_plate in ("", "UNKNOWN")
    return diag in ALERT_DIAGNOSTICS or diag == "PLATE_MISSING_OR_OBSCURED" or not empty_ocr


def calculate_fine(duration_sec) -> float:
    """fine_amount = 500.0 + (max(0, (duration_sec - 30) // 10) * 200.0)"""
    buckets = max(0, (int(duration_sec) - VIOLATION_THRESHOLD_SECONDS) // 10)
    return BASE_FINE + buckets * FINE_STEP_PER_10S


def _fine_to_paise(fine_amount) -> int:
    return int(round(float(fine_amount) * 100))


# --------------------------------------------------------------------- #
# ANPR pipeline -- runs OFF the video thread.
# --------------------------------------------------------------------- #
plate_reader = PlateReader(use_gpu=False)
anpr_executor = ThreadPoolExecutor(max_workers=5, thread_name_prefix="ANPR")

# One dwell episode per (track_id, start_frame). Guarded by _episodes_lock.
_episodes = {}
# Verified plate -> the episode key that owns its warning/penalty for this upload session.
# A second episode that resolves to the same plate is merged into it. Guarded by _episodes_lock.
_plate_primary = {}
_episodes_lock = threading.Lock()
# Episodes whose annotated snapshot should be refreshed from the next frame.
_snapshot_requests = set()
# Bumped on every upload; stale background work checks it and stops.
_session_generation = 0
# When the current upload session began. The Live feed lists unreadable vehicles only from this
# session, so incidents from earlier runs do not flood it. Guarded by _episodes_lock.
_session_started_at = time.strftime("%Y-%m-%d %H:%M:%S")


# --------------------------------------------------------------------- #
# Unreadable-plate incident workflow (officer verification + audit trail)
# --------------------------------------------------------------------- #
CAT_NO_PLATE = "No Plate Number"
CAT_BLURRY = "Blurry Plate Number"
CAT_WRONG = "Unreadable"
INCIDENT_CATEGORIES = (CAT_NO_PLATE, CAT_BLURRY, CAT_WRONG)

STATUS_PENDING = "Pending"
STATUS_REVIEW = "Under Review"
STATUS_VERIFIED = "Verified"
STATUS_INVESTIGATE = "Requires Further Investigation"
STATUS_RESOLVED = "Resolved"
INCIDENT_STATUSES = (STATUS_PENDING, STATUS_REVIEW, STATUS_VERIFIED, STATUS_INVESTIGATE, STATUS_RESOLVED)

CONTACT_NOT_ELIGIBLE = "Not Eligible - Owner Unidentified"
CONTACT_AWAITING = "Awaiting Manual Identification"
CONTACT_FOLLOW_UP = "Follow-up Required"
CONTACT_OWNER_IDENTIFIED = "Owner Identified"
CONTACT_NOTICE_SENT = "Notice Sent"   # only ever set by the legacy resolve flow, never by Acknowledge

INDIAN_PLATE_RE = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,2}[0-9]{4}$")
OFFICER_REMARKS_MAX = 200

DECISION_CORRECT_PLATE = "Correct plate number identified"
# Blurry only: the officer cannot read the plate from the photo either. The incident moves to the
# Unreadable category. Nothing is sent, charged or written to the violations table.
DECISION_TRANSFER_UNREADABLE = "Cannot read from image - move to Unreadable"

# decision -> (incident_status, contact_status). contact_status None = decided at save time.
NO_PLATE_DECISIONS = {
    "Missing plate confirmed": (STATUS_VERIFIED, CONTACT_NOT_ELIGIBLE),
    "Plate covered or obstructed": (STATUS_VERIFIED, CONTACT_NOT_ELIGIBLE),
    "Plate visible in another frame": (STATUS_REVIEW, CONTACT_AWAITING),
    DECISION_CORRECT_PLATE: (STATUS_VERIFIED, None),   # lets the officer type a plate read from the photo
    "Camera or image quality issue": (STATUS_INVESTIGATE, CONTACT_NOT_ELIGIBLE),
    "Requires further investigation": (STATUS_INVESTIGATE, CONTACT_FOLLOW_UP),
}
PLATE_ISSUE_DECISIONS = {   # Blurry Plate Number and Unreadable
    DECISION_CORRECT_PLATE: (STATUS_VERIFIED, None),
    "Still unreadable after verification": (STATUS_INVESTIGATE, CONTACT_NOT_ELIGIBLE),
    "Camera or image quality issue": (STATUS_INVESTIGATE, CONTACT_NOT_ELIGIBLE),
    "Requires further investigation": (STATUS_INVESTIGATE, CONTACT_FOLLOW_UP),
}
BLURRY_DECISIONS = dict(PLATE_ISSUE_DECISIONS)
BLURRY_DECISIONS[DECISION_TRANSFER_UNREADABLE] = (STATUS_INVESTIGATE, CONTACT_NOT_ELIGIBLE)

# Registry match found only at low confidence (partial or blurred plate).
REASON_PARTIAL_PLATE = "PLATE_PARTIAL_OR_LOW_CONFIDENCE"
REASON_UNREGISTERED = "PLATE_UNREGISTERED"
REASON_LABELS = {
    REASON_PARTIAL_PLATE: "Partially visible plate, OCR not confident",
    "PLATE_MISSING_OR_OBSCURED": "Plate not detected (missing or obscured)",
    "MOTION_BLUR_OR_ANGLE": "Motion blur or extreme viewing angle",
    "LOW_LIGHT_OR_GLARE": "Low light or glare on the plate",
    REASON_UNREGISTERED: "Plate read but not registered in database",
}

# (column, DDL) pairs added to officer_alerts in place; existing rows and data are kept.
INCIDENT_COLUMNS = (
    ("category", "TEXT DEFAULT 'No Plate Number'"),
    ("original_ocr_text", "TEXT"),
    ("manual_plate_number", "TEXT"),
    ("is_manual_entry", "INTEGER DEFAULT 0"),
    ("incident_status", "TEXT DEFAULT 'Pending'"),
    ("contact_status", "TEXT DEFAULT 'Not Eligible - Owner Unidentified'"),
    ("verification_decision", "TEXT"),
    ("officer_remarks", "TEXT"),
    ("verified_by", "TEXT"),
    ("verified_at", "TEXT"),
)


def _clean_ocr_text(ocr_text) -> str:
    """OCR candidates joined for display. 'UNKNOWN' is the placeholder for 'nothing read'."""
    text = str(ocr_text or "").strip()
    return "" if text.upper() == "UNKNOWN" else text


def _classify_unreadable(reason, ocr_text):
    """Return (category, initial_contact_status) for a new unreadable-plate alert:
      - If no plate is present / missing / obscured and nothing was read by OCR:
          -> No Plate Number (CAT_NO_PLATE)
      - If blur, glare, low-light, or partial text (< 4 chars) was detected:
          -> Blurry Plate Number (CAT_BLURRY)
      - If OCR read 4+ characters that match no registered vehicle (sharp/unregistered):
          -> Unreadable (CAT_WRONG)
    """
    text = str(ocr_text or "").strip()
    if text.upper() == "UNKNOWN":   # placeholder for "OCR read nothing", not a reading
        text = ""

    clean = re.sub(r"[^A-Za-z0-9]", "", text)

    # 1. Plate not detected / missing / obscured and nothing was read -> No Plate Number
    if not clean:
        return CAT_NO_PLATE, CONTACT_NOT_ELIGIBLE

    # 2. Partial reading (< 4 characters) -> Blurry Plate Number
    if len(clean) < 4:
        return CAT_BLURRY, CONTACT_AWAITING

    # 3. Genuine blur, glare, or low-light diagnosis -> Blurry Plate Number
    if reason in ("MOTION_BLUR_OR_ANGLE", "LOW_LIGHT_OR_GLARE", REASON_PARTIAL_PLATE):
        return CAT_BLURRY, CONTACT_AWAITING

    # 4. Clear/plausible plate (>= 4 chars) on a sharp crop that is unregistered -> Unreadable
    return CAT_WRONG, CONTACT_AWAITING


def _ensure_schema():
    """Non-destructive PRAGMA schema verification: ensures officers and violations tables exist."""
    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS officers (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       name TEXT NOT NULL,
                       pin_hash TEXT NOT NULL,
                       sector TEXT NOT NULL,
                       email TEXT UNIQUE NOT NULL
                   )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS officer_alerts (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       violation_id INTEGER,
                       track_id INTEGER,
                       vehicle_type TEXT,
                       reason TEXT NOT NULL,
                       evidence_url TEXT,
                       sector TEXT,
                       timestamp TEXT,
                       is_seen INTEGER DEFAULT 0
                   )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS vehicles (
                    vehicle_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_number TEXT UNIQUE NOT NULL,
                    owner_name TEXT NOT NULL,
                    phone_number TEXT,
                    email TEXT NOT NULL
                )"""
            )
            alert_cols = {r[1] for r in conn.execute("PRAGMA table_info(officer_alerts)")}
            for col, ddl in (("duration_sec", "INTEGER"), ("fine_amount", "REAL"), ("evidence_path", "TEXT")):
                if col not in alert_cols:
                    conn.execute(f"ALTER TABLE officer_alerts ADD COLUMN {col} {ddl}")
            alert_cols = {r[1] for r in conn.execute("PRAGMA table_info(officer_alerts)")}
            first_incident_migration = "category" not in alert_cols
            for col, ddl in INCIDENT_COLUMNS:
                if col not in alert_cols:
                    logger.info("Migrating officer_alerts table: adding missing column '%s'.", col)
                    conn.execute(f"ALTER TABLE officer_alerts ADD COLUMN {col} {ddl}")
            conn.execute("UPDATE officer_alerts SET category = ? WHERE category = 'Wrong Plate Number'",
                         (CAT_WRONG,))
            if first_incident_migration:
                conn.execute(
                    """UPDATE officer_alerts
                       SET category = CASE WHEN reason IN ('MOTION_BLUR_OR_ANGLE', 'LOW_LIGHT_OR_GLARE')
                                           THEN 'Blurry Plate Number' ELSE 'No Plate Number' END,
                           contact_status = CASE WHEN reason IN ('MOTION_BLUR_OR_ANGLE', 'LOW_LIGHT_OR_GLARE')
                                           THEN 'Awaiting Manual Identification'
                                           ELSE 'Not Eligible - Owner Unidentified' END"""
                )
                conn.execute(
                    """UPDATE officer_alerts SET incident_status = 'Resolved', contact_status = 'Notice Sent'
                       WHERE violation_id IS NOT NULL AND is_seen = 1"""
                )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS incident_audit_log (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       incident_id INTEGER NOT NULL,
                       officer_identity TEXT,
                       verification_decision TEXT,
                       officer_remarks TEXT,
                       previous_status TEXT,
                       updated_status TEXT,
                       manual_plate_number TEXT,
                       verified_at TEXT
                   )"""
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_incident_audit_incident ON incident_audit_log(incident_id)")
            conn.execute(
                """CREATE TABLE IF NOT EXISTS violations (
                       violation_id INTEGER PRIMARY KEY AUTOINCREMENT
                   )"""
            )
            required_columns = {
                "track_id": "INTEGER",
                "plate_number": "TEXT",
                "vehicle_type": "TEXT",
                "duration_sec": "INTEGER",
                "fine_amount": "REAL",
                "status": "TEXT DEFAULT 'UNPAID'",
                "sms_status": "TEXT DEFAULT 'pending'",
                "evidence_path": "TEXT",
                "timestamp": "TEXT",
                "penalty_notice_sent": "INTEGER DEFAULT 0",
                "payment_link_id": "TEXT",
                "razorpay_order_id": "TEXT",
                "razorpay_order_amount": "INTEGER",
                "razorpay_payment_id": "TEXT",
                "paid_at": "TEXT",
                "sector": "TEXT DEFAULT 'Station Road Sector'",
            }
            existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(violations)")}
            for col, col_type in required_columns.items():
                if col not in existing_cols:
                    logger.info("Migrating violations table: adding missing column '%s'.", col)
                    conn.execute(f"ALTER TABLE violations ADD COLUMN {col} {col_type}")
            conn.commit()
    except Exception:
        logger.exception("Failed to verify/upgrade database schema.")


def _ensure_violations_schema():
    """Backward-compatible alias for _ensure_schema."""
    _ensure_schema()


_ensure_schema()


_PLATE_STRUCT_RE = re.compile(r"^([A-Z]{2})([0-9]{1,2})([A-Z]{1,2})([0-9]{4})$")


def _decompose_plate(plate: str):
    m = _PLATE_STRUCT_RE.match(plate)
    if not m:
        return None
    state, district, series, number = m.groups()
    return {"state": state, "district": district, "series": series, "number": number, "full": plate}


def _fetch_all_vehicles():
    with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM vehicles").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            clean = re.sub(r"[^A-Z0-9]", "", str(d.get("plate_number", "")).upper())
            d["_clean_plate"] = clean
            d["_struct"] = _decompose_plate(clean)
            out.append(d)
        return out


def _is_known_confusion(a: str, b: str) -> bool:
    return a == b or frozenset((a, b)) in CONFUSION_PAIRS


def _state_series(plate: str):
    parts = _decompose_plate(plate)
    if not parts:
        return None, None
    return parts["state"], parts["series"]


def _damerau_le1(a: str, b: str) -> bool:
    if a == b:
        return True
    la, lb = len(a), len(b)
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            i = diffs[0]
            if a[i] == b[i + 1] and a[i + 1] == b[i]:
                return True
        return False
    if abs(la - lb) == 1:
        longer, shorter = (a, b) if la > lb else (b, a)
        return any(longer[:i] + longer[i + 1:] == shorter for i in range(len(longer)))
    return False


def _level1_exact(candidates: list, vehicles: list):
    plate_index = {v["_clean_plate"]: v for v in vehicles}
    for c in candidates:
        if c in plate_index:
            return plate_index[c], f"exact match on '{c}'"
    return None, None


def _level2_full_plate_fuzzy(candidates: list, vehicles: list):
    hits, reasons = {}, {}
    for c in candidates:
        c_clean = re.sub(r"[^A-Z0-9]", "", c.upper())
        c_state, c_series = _state_series(c_clean)
        for v in vehicles:
            plate = v["_clean_plate"]
            if len(plate) == len(c_clean):
                diffs = [(x, y) for x, y in zip(c_clean, plate) if x != y]
                # Up to 3 known glyph confusions (or 4 when state+district+series prefix matches, e.g. EV plates)
                max_diffs = 4 if (len(c_clean) >= 8 and c_clean[:6] == plate[:6]) else 3
                if 0 < len(diffs) <= max_diffs and all(_is_known_confusion(x, y) for x, y in diffs):
                    hits[v["vehicle_id"]] = v
                    reasons.setdefault(v["vehicle_id"], f"glyph-confusion ({len(diffs)} chars) vs candidate '{c_clean}'")
                    continue
            if c_state is not None:
                v_state, v_series = _state_series(plate)
                if c_state == v_state and c_series == v_series and _damerau_le1(c_clean, plate):
                    hits[v["vehicle_id"]] = v
                    reasons.setdefault(v["vehicle_id"], f"state+series-locked Damerau<=1 vs candidate '{c_clean}'")
    if len(hits) == 1:
        vid = next(iter(hits))
        return hits[vid], reasons[vid]
    if len(hits) > 1:
        return "AMBIGUOUS", [v["_clean_plate"] for v in hits.values()]
    return None, None


def _digit_permutation_match(token: str, number: str, max_position_diffs: int = 2) -> bool:
    if len(token) != len(number) or not token.isdigit():
        return False
    if sorted(token) != sorted(number):
        return False
    diffs = sum(1 for a, b in zip(token, number) if a != b)
    return 0 < diffs <= max_position_diffs


def _level3_numeric_high(candidates: list, vehicles: list):
    # Pass A: exact 4-digit number match or token contains 4-digit number
    hits_exact, reasons_exact = {}, {}
    for c in candidates:
        token = re.sub(r"[^0-9]", "", c)
        if len(token) < 4:
            continue
        for v in vehicles:
            struct = v["_struct"]
            if not struct:
                continue
            number = struct["number"]
            if token == number or (len(token) >= 4 and token.endswith(number)):
                hits_exact[v["vehicle_id"]] = v
                reasons_exact.setdefault(v["vehicle_id"], f"exact numeric match: token '{token}' ends with {number}")

    if len(hits_exact) == 1:
        vid = next(iter(hits_exact))
        return hits_exact[vid], reasons_exact[vid]
    if len(hits_exact) > 1:
        return "AMBIGUOUS", [v["_clean_plate"] for v in hits_exact.values()]

    # Pass B: digit permutations and 1-glyph confusion fallback
    hits, reasons = {}, {}
    for c in candidates:
        token = re.sub(r"[^0-9]", "", c)
        if len(token) < 3:
            continue
        for v in vehicles:
            struct = v["_struct"]
            if not struct:
                continue
            number = struct["number"]
            if _digit_permutation_match(token, number):
                hits[v["vehicle_id"]] = v
                reasons.setdefault(v["vehicle_id"], f"digit permutation: token '{token}' vs {number}")
                continue
            if len(token) == len(number) == 4:
                diffs = [(x, y) for x, y in zip(token, number) if x != y]
                if len(diffs) == 1 and _is_known_confusion(*diffs[0]):
                    hits[v["vehicle_id"]] = v
                    reasons.setdefault(v["vehicle_id"], f"numeric 1-glyph confusion: token '{token}' vs {number}")

    if len(hits) == 1:
        vid = next(iter(hits))
        return hits[vid], reasons[vid]
    if len(hits) > 1:
        return "AMBIGUOUS", [v["_clean_plate"] for v in hits.values()]
    return None, None


def _level3_scrambled_compound(candidates: list, vehicles: list):
    hits, reasons = {}, {}
    for c in candidates:
        token = re.sub(r"[^A-Z0-9]", "", c.upper())
        if len(token) < 8:
            continue
        token_letters = Counter(ch for ch in token if ch.isalpha())
        for v in vehicles:
            struct = v["_struct"]
            if not struct:
                continue
            number, district = struct["number"], struct["district"]
            needed_letters = Counter(struct["state"] + struct["series"])
            if any(token_letters[ch] < n for ch, n in needed_letters.items()):
                continue
            idx = token.find(number)
            if idx < 0:
                continue
            remainder = token[:idx] + token[idx + len(number):]
            if district not in remainder:
                continue
            hits[v["vehicle_id"]] = v
            reasons.setdefault(
                v["vehicle_id"],
                f"scrambled compound: token '{token}' contains state/series {struct['state']}{struct['series']}, "
                f"district {district} and number {number}",
            )
    if len(hits) == 1:
        vid = next(iter(hits))
        return hits[vid], reasons[vid]
    if len(hits) > 1:
        return "AMBIGUOUS", [v["_clean_plate"] for v in hits.values()]
    return None, None


def _level3_numeric_low(candidates: list, vehicles: list):
    hits, reasons = {}, {}
    for c in candidates:
        token = re.sub(r"[^0-9]", "", c)
        if len(token) < 3:
            continue
        for v in vehicles:
            struct = v["_struct"]
            if not struct:
                continue
            number, district = struct["number"], struct["district"]

            if len(token) < len(number) and (number.endswith(token) or number.startswith(token)):
                hits[v["vehicle_id"]] = v
                reasons.setdefault(v["vehicle_id"], f"numeric fragment '{token}' vs plate number {number}")
                continue

            if len(token) > len(number) and (token.endswith(number) or token.startswith(number)):
                hits[v["vehicle_id"]] = v
                reasons.setdefault(v["vehicle_id"], f"numeric compound '{token}' contains {number}")
                continue

            if (
                len(token) == len(number)
                and token.isdigit()
                and token != number
                and sorted(token) == sorted(number)
            ):
                hits[v["vehicle_id"]] = v
                reasons.setdefault(v["vehicle_id"], f"scrambled digit permutation '{token}' vs {number}")
                continue

            if district and token.startswith(district) and len(token) >= len(district) + 2:
                remainder = token[len(district):]
                if remainder in number:
                    hits[v["vehicle_id"]] = v
                    reasons.setdefault(v["vehicle_id"], f"district+number compound '{token}' vs {district}/{number}")
    if len(hits) == 1:
        vid = next(iter(hits))
        return hits[vid], reasons[vid]
    if len(hits) > 1:
        return "AMBIGUOUS", [v["_clean_plate"] for v in hits.values()]
    return None, None


def _lookup_vehicle(candidates: list, track_id=None):
    if not candidates:
        return None, "high"
    try:
        vehicles = _fetch_all_vehicles()
    except Exception:
        logger.exception("DB read failed during plate lookup.")
        return None, "high"

    # Expand multi-row plate fragments (e.g. 'KT03' and 'LH7314' -> 'KT03LH7314')
    expanded_cands = list(candidates)
    for a in candidates:
        for b in candidates:
            if a != b and 2 <= len(a) <= 5 and 3 <= len(b) <= 7:
                comb = a + b
                if comb not in expanded_cands:
                    expanded_cands.append(comb)

    for level_fn, level_name in (
        (_level1_exact, "level1-exact"),
        (_level2_full_plate_fuzzy, "level2-fuzzy"),
        (_level3_numeric_high, "level3-numeric-high"),
        (_level3_scrambled_compound, "level3-scrambled-compound"),
    ):
        match, reason = level_fn(expanded_cands, vehicles)
        if match == "AMBIGUOUS":
            logger.warning("[ANPR] Track %s: ambiguous %s match (%s) -- skipping.", track_id, level_name, reason)
            return None, "high"
        if match is not None:
            logger.info(
                "[ANPR] Track %s: %s -> vehicle_id=%s plate=%s owner=%s (%s)",
                track_id, level_name, match["vehicle_id"], match["_clean_plate"], match.get("owner_name"), reason,
            )
            return match, "high"

    match, reason = _level3_numeric_low(candidates, vehicles)
    if match == "AMBIGUOUS":
        logger.warning("[ANPR] Track %s: ambiguous LOW-confidence match (%s) -- skipping.", track_id, reason)
        return None, "low"
    if match is not None:
        logger.info(
            "[ANPR] Track %s: LOW-CONFIDENCE match -> vehicle_id=%s plate=%s (%s). auto_email=%s",
            track_id, match["vehicle_id"], match["_clean_plate"], reason, AUTO_EMAIL_ON_LOW_CONFIDENCE,
        )
        return match, "low"

    return None, "high"


# --------------------------------------------------------------------- #
# Database helpers
# --------------------------------------------------------------------- #
_current_active_sector = "Station Road Sector"
_active_sector_lock = threading.Lock()

_current_active_officer = {}
_active_officer_lock = threading.Lock()


def _set_active_officer(officer: dict):
    """Record the logged-in officer (name, email, sector)."""
    global _current_active_officer
    with _active_officer_lock:
        _current_active_officer = {
            "name": str(officer.get("name") or ""),
            "email": str(officer.get("email") or "").strip(),
            "sector": str(officer.get("sector") or ""),
        }


def _clear_active_officer():
    """Forget the logged-in officer on logout."""
    global _current_active_officer
    with _active_officer_lock:
        _current_active_officer = {}


def _get_active_officer() -> dict:
    with _active_officer_lock:
        return dict(_current_active_officer)


def _alert_recipients() -> list:
    """Return [(name, email)] for the logged-in officer only."""
    officer = _get_active_officer()
    email = officer.get("email", "")
    if not email:
        return []
    return [(officer.get("name", ""), email)]


def _get_active_sector() -> str:
    """Resolve active sector from request context, active session, or global officer state."""
    try:
        if has_request_context():
            sec = request.args.get("sector") or session.get("sector")
            if sec and str(sec).strip():
                return str(sec).strip()
    except Exception:
        pass
    with _active_sector_lock:
        return _current_active_sector


def _set_active_sector(sector_name: str):
    """Set active sector globally when an officer authenticates or selects a sector."""
    global _current_active_sector
    if sector_name and str(sector_name).strip():
        with _active_sector_lock:
            _current_active_sector = str(sector_name).strip()


def _insert_violation_row(track_id, plate_number, vehicle_type, duration_sec, fine_amount, evidence_path, sms_status, sector=None):
    if not sector:
        sector = _get_active_sector()
    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            cur = conn.execute(
                """INSERT INTO violations
                   (track_id, plate_number, vehicle_type, duration_sec, fine_amount, status, sms_status, evidence_path, timestamp, sector)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    track_id, plate_number, vehicle_type, int(duration_sec), float(fine_amount), "UNPAID",
                    sms_status, evidence_path, time.strftime("%Y-%m-%d %H:%M:%S"), sector or "Station Road Sector",
                ),
            )
            conn.commit()
            return cur.lastrowid
    except Exception:
        logger.exception("Failed to insert violation row for track_id=%s", track_id)
        return None


def _update_alert_dwell(track_id, duration_sec, fine_amount):
    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            conn.execute(
                """UPDATE officer_alerts
                   SET duration_sec = ?, fine_amount = ?
                   WHERE track_id = ? AND violation_id IS NULL AND is_seen = 0""",
                (int(duration_sec), float(fine_amount), track_id),
            )
            conn.commit()
    except Exception:
        pass


def _update_violation_dwell(violation_id, duration_sec, fine_amount):
    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            conn.execute(
                "UPDATE violations SET duration_sec = ?, fine_amount = ? WHERE violation_id = ?",
                (int(duration_sec), float(fine_amount), violation_id),
            )
            conn.commit()
    except Exception:
        logger.exception("Failed to update dwell/fine for violation_id=%s", violation_id)


def _update_sms_status(violation_id, sms_status):
    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            if sms_status == "sent":
                conn.execute(
                    "UPDATE violations SET sms_status = ?, penalty_notice_sent = 1 WHERE violation_id = ?",
                    (sms_status, violation_id),
                )
            else:
                conn.execute("UPDATE violations SET sms_status = ? WHERE violation_id = ?", (sms_status, violation_id))
            conn.commit()
    except Exception:
        logger.exception("Failed to update sms_status for violation_id=%s", violation_id)


def _get_violation(violation_id):
    with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM violations WHERE violation_id = ?", (violation_id,)).fetchone()
    return dict(row) if row else None


def _get_violation_by_order(order_id):
    with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM violations WHERE razorpay_order_id = ? ORDER BY violation_id DESC LIMIT 1",
            (order_id,),
        ).fetchone()
    return dict(row) if row else None


def _mark_paid(violation_id, payment_id=None):
    """Set status to PAID. Only verified payment paths call this."""
    with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
        cur = conn.execute(
            """UPDATE violations
               SET status = 'PAID', paid_at = ?, razorpay_payment_id = COALESCE(?, razorpay_payment_id)
               WHERE violation_id = ? AND status != 'PAID'""",
            (time.strftime("%Y-%m-%d %H:%M:%S"), payment_id, violation_id),
        )
        conn.commit()
        return cur.rowcount > 0


def _reset_session_violations(clear_db=False):
    """Reset in-memory tracking episodes and optionally clear database violation/alert logs.
    When clear_db=True (default on new video upload/reset), wipes violations and officer_alerts
    so dashboards start fresh at 0. Preserves registered vehicles and officer logins."""
    global _session_generation, _session_started_at
    with _episodes_lock:
        _session_generation += 1
        _session_started_at = time.strftime("%Y-%m-%d %H:%M:%S")
        _episodes.clear()
        _plate_primary.clear()
        _snapshot_requests.clear()
        if clear_db:
            try:
                with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
                    v_deleted = conn.execute("DELETE FROM violations").rowcount
                    a_deleted = conn.execute("DELETE FROM officer_alerts").rowcount
                    conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('violations', 'officer_alerts')")
                    conn.commit()
                    conn.execute("VACUUM")
                logger.info("Automatic Reset: Cleared %d violation(s) and %d alert(s) for clean session %d.",
                            v_deleted, a_deleted, _session_generation)
            except Exception:
                logger.exception("Failed to clear previous violation records on new session.")
        else:
            _retire_stale_alerts()
            logger.info("New upload: started session %d (existing records kept).", _session_generation)


def _retire_stale_alerts():
    """Mark officer alerts from earlier runs or uploads as seen."""
    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            cur = conn.execute("UPDATE officer_alerts SET is_seen = 1 WHERE is_seen = 0")
            conn.commit()
            if cur.rowcount:
                logger.info("Retired %d stale officer alert(s) from earlier sessions.", cur.rowcount)
    except Exception:
        logger.exception("Could not retire stale officer alerts.")


def _save_evidence(native_crop, filename_stub: str) -> "str | None":
    evidence_path = os.path.join(EVIDENCE_DIR, f"{filename_stub}_{int(time.time())}.jpg")
    try:
        cv2.imwrite(evidence_path, native_crop)
        return evidence_path
    except Exception:
        logger.exception("Failed to save evidence image (%s).", filename_stub)
        return None


def _commit_locked(key, ep):
    if ep.get("duplicate_of"):
        return
    if not ep["ocr_done"] or ep["latest_elapsed"] < VIOLATION_THRESHOLD_SECONDS:
        return

    duration = ep["latest_elapsed"]
    fine = calculate_fine(duration)

    if ep["sms_status"] == "unresolved":
        diag = ep.get("diagnostic") or "PLATE_MISSING_OR_OBSCURED"
        plate_text = ep.get("plate_text")
        candidates = [c for c in str(plate_text or "").split(",") if c and c.upper() != "UNKNOWN"]
        if not _should_alert_unresolved(diag, candidates, plate_text):
            return
        if not ep.get("alert_raised"):
            ep["alert_raised"] = True
            anpr_executor.submit(
                _raise_officer_alert, None, key[0], ep["vehicle_type"],
                diag, ep["evidence_path"], _get_active_sector(),
                duration_sec=duration, fine_amount=fine,
                plate_evidence_path=ep.get("plate_evidence_path"),
                ocr_text=plate_text,
            )
        else:
            if duration != ep.get("duration_written"):
                ep["duration_written"] = duration
                anpr_executor.submit(_update_alert_dwell, key[0], duration, fine)
        return

    if ep["row_id"] is None:
        sector = _get_active_sector()
        row_id = _insert_violation_row(
            key[0], ep["plate_text"], ep["vehicle_type"], duration, fine, ep["evidence_path"], ep["sms_status"],
            sector=sector,
        )
        if row_id is None:
            return
        ep["row_id"] = row_id
        ep["duration_written"] = duration
        logger.info("[VIOLATION] Track %s: row %s written at %ss, fine Rs %.2f (%s).",
                    key[0], row_id, duration, fine, ep["sms_status"])
        return

    if duration != ep["duration_written"]:
        _update_violation_dwell(ep["row_id"], duration, fine)
        ep["duration_written"] = duration


def _diagnose_unreadable(native_crop, focused_crop=None) -> str:
    """Classify why a plate could not be read, from the native crop's brightness and
    Laplacian blur variance. Checks focused plate crop first if available. Never raises."""
    target = focused_crop if (focused_crop is not None and isinstance(focused_crop, np.ndarray) and focused_crop.size > 0) else native_crop
    try:
        gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY) if target.ndim == 3 else target
        mean_level = float(gray.mean())
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if blur_var < BLUR_LAPLACIAN_VAR and target is not native_crop and native_crop is not None and getattr(native_crop, 'size', 0) > 0:
            ngray = cv2.cvtColor(native_crop, cv2.COLOR_BGR2GRAY) if native_crop.ndim == 3 else native_crop
            nblur = float(cv2.Laplacian(ngray, cv2.CV_64F).var())
            blur_var = max(blur_var, nblur)
    except Exception:
        logger.exception("Unreadable-plate diagnostics failed; using default reason.")
        return "PLATE_MISSING_OR_OBSCURED"
    if mean_level < DARK_MEAN_THRESHOLD or mean_level > GLARE_MEAN_THRESHOLD:
        return "LOW_LIGHT_OR_GLARE"
    if blur_var < BLUR_LAPLACIAN_VAR:
        return "MOTION_BLUR_OR_ANGLE"
    return "PLATE_MISSING_OR_OBSCURED"


def _static_evidence_url(evidence_path):
    if not evidence_path:
        return None
    return f"/static/evidence/{os.path.basename(str(evidence_path))}"


def _raise_officer_alert(violation_id, track_id, vehicle_type, reason, evidence_path, sector,
                         duration_sec=None, fine_amount=None, plate_evidence_path=None, ocr_text=None):
    alert_id = None
    original_ocr_text = _clean_ocr_text(ocr_text)
    category, contact_status = _classify_unreadable(reason, original_ocr_text)
    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            cur = conn.execute(
                """INSERT INTO officer_alerts
                   (violation_id, track_id, vehicle_type, reason, evidence_url, sector, timestamp, is_seen,
                    duration_sec, fine_amount, evidence_path,
                    category, original_ocr_text, incident_status, contact_status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?)""",
                (violation_id, track_id, vehicle_type, reason, _static_evidence_url(plate_evidence_path or evidence_path),
                 sector, time.strftime("%Y-%m-%d %H:%M:%S"),
                 None if duration_sec is None else int(duration_sec),
                 None if fine_amount is None else float(fine_amount), evidence_path,
                 category, original_ocr_text, STATUS_PENDING, contact_status),
            )
            alert_id = cur.lastrowid
            conn.commit()
    except Exception:
        logger.exception("Failed to record officer alert for violation %s.", violation_id)
        return None

    recipients = _alert_recipients()
    logger.warning("[ALERT] Violation %s (track %s): %s. Notifying %d logged-in officer(s) in '%s'.",
                   violation_id, track_id, reason, len(recipients), sector)
    if not recipients:
        logger.warning("No officer is logged in; alert %s is shown on the dashboard only.", alert_id)
    ref = violation_id if violation_id is not None else f"A{alert_id}"
    for name, email in recipients:
        try:
            send_officer_alert_email(email, name, ref, track_id, vehicle_type, reason, sector,
                                     evidence_path=evidence_path)
        except Exception:
            logger.exception("Officer alert e-mail failed for violation %s.", violation_id)
    return alert_id


def _box_overlap(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)


def _find_verified_match(key, generation, box, candidates):
    if box is not None:
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        for other_key, other in _episodes.items():
            if other_key == key or other["generation"] != generation:
                continue
            if other.get("vehicle") is None or other.get("duplicate_of") or other.get("box") is None:
                continue
            ob = other["box"]
            ocx, ocy = (ob[0] + ob[2]) / 2.0, (ob[1] + ob[3]) / 2.0
            x_overlap = max(0, min(box[2], ob[2]) - max(box[0], ob[0]))
            min_width = min(box[2] - box[0], ob[2] - ob[0])
            # Only match if high spatial IoU (> 0.45), or an upper/lower vertical split of the SAME bike
            # (heavy horizontal overlap > 65% AND vertical separation between 40 and 220 px)
            is_vertical_split = (x_overlap > 0.65 * min_width) and (40 < abs(cy - ocy) < 220)
            if _box_overlap(box, ob) > 0.45 or is_vertical_split:
                return other_key
    for c in candidates or []:
        if len(c) < 4:
            continue
        for plate, pk in _plate_primary.items():
            if pk != key and pk in _episodes and _episodes[pk]["generation"] == generation and c in plate:
                return pk
    return None


UNREADABLE_DEDUP_IOU = 0.45
UNREADABLE_DEDUP_DX = 25
UNREADABLE_DEDUP_DY = 25


def _same_spot(a, b) -> bool:
    if _box_overlap(a, b) > UNREADABLE_DEDUP_IOU:
        return True
    acx, acy = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    bcx, bcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    return abs(acx - bcx) < UNREADABLE_DEDUP_DX and abs(acy - bcy) < UNREADABLE_DEDUP_DY


def _find_unreadable_match(key, generation, box):
    if box is None:
        return None
    for other_key, other in _episodes.items():
        if other_key == key or other["generation"] != generation:
            continue
        if other.get("duplicate_of") or other.get("box") is None:
            continue
        if other.get("sms_status") != "unresolved" or not other.get("alert_raised"):
            continue
        if _same_spot(box, other["box"]):
            return other_key
    return None


def _process_violation_job(key, generation, track_id, vehicle_type, native_crop, cls_id=None):
    """Background thread: OCR, lookup, evidence save, and the 20s warning email."""
    try:
        candidates = plate_reader.read_vehicle_candidates(native_crop, cls_id)
    except Exception:
        logger.exception("Plate OCR raised unexpectedly for track_id=%s.", track_id)
        candidates = []

    logger.info("[ANPR] Track %s (class %s): OCR candidates = %s", track_id, cls_id, candidates)

    diagnostic = None
    vehicle, confidence = (None, "high")
    if candidates:
        vehicle, confidence = _lookup_vehicle(candidates, track_id=track_id)

    if LOW_CONFIDENCE_TO_BLURRY and vehicle is not None and confidence != "high":
        diagnostic = REASON_PARTIAL_PLATE
        vehicle = None

    focused_crop = plate_reader.extract_plate_evidence_crop(native_crop, cls_id)

    if vehicle is not None:
        plate_text = vehicle["_clean_plate"]
        owner = vehicle.get("owner_name") or "Vehicle Owner"
        email = vehicle.get("email")
        evidence_path = _save_evidence(native_crop, f"{plate_text}_{track_id}")
        plate_evidence_path = _save_evidence(focused_crop, f"PLATE_{plate_text}_{track_id}")
        sms_status = "pending"
        logger.info("[ANPR] Track %s: verified plate %s (owner: %s) -> sms_status=pending",
                    track_id, plate_text, owner)
    else:
        plate_text = ",".join(candidates)[:120] if candidates else "UNKNOWN"
        owner = email = None
        evidence_path = _save_evidence(native_crop, f"UNRESOLVED_track{track_id}")
        plate_evidence_path = _save_evidence(focused_crop, f"PLATE_track{track_id}")
        sms_status = "unresolved"
        if not diagnostic:
            diagnostic = _diagnose_unreadable(native_crop, focused_crop=focused_crop)
            clean_cands = [re.sub(r"[^A-Za-z0-9]", "", c) for c in (candidates or [])]
            if diagnostic == "PLATE_MISSING_OR_OBSCURED" and any(len(c) >= 4 for c in clean_cands):
                diagnostic = REASON_UNREGISTERED
        logger.warning("[ANPR] Track %s: no registered plate verified from %s -- unresolved (%s); "
                       "no warning e-mail, officer alert will be raised at 20s.",
                       track_id, candidates, diagnostic)

    with _episodes_lock:
        ep = _episodes.get(key)
        if ep is None or ep["generation"] != generation:
            return
        if vehicle is not None:
            primary_key = _plate_primary.get(plate_text)
            primary_ep = _episodes.get(primary_key) if primary_key is not None else None
            if primary_key is not None and primary_key != key and primary_ep is not None \
                    and primary_ep["generation"] == generation:
                ep.update(ocr_done=True, vehicle=vehicle, plate_text=plate_text,
                          sms_status="duplicate_merged", duplicate_of=primary_key)
                logger.warning("[ANPR] Track %s reads %s, already owned by episode %s; merged, no new e-mail.",
                               track_id, plate_text, primary_key)
                return
            _plate_primary.setdefault(plate_text, key)
        ep.update(
            ocr_done=True,
            ocr_running=False,
            vehicle=vehicle,
            confidence=confidence,
            plate_text=plate_text,
            owner=owner,
            email=email,
            evidence_path=evidence_path,
            plate_evidence_path=plate_evidence_path,
            sms_status=sms_status,
            diagnostic=diagnostic,
        )
        if sms_status == "unresolved" and not ep.get("alert_raised"):
            match = _find_verified_match(key, generation, ep.get("box"), candidates)
            match_kind = "verified"
            if match is None:
                match = _find_unreadable_match(key, generation, ep.get("box"))
                match_kind = "unreadable"
            if match is not None:
                ep["alert_raised"] = True
                ep["duplicate_of"] = match
                logger.info("[ANPR] Track %s is the same vehicle as %s episode %s; unreadable alert suppressed.",
                            track_id, match_kind, match)
        if sms_status == "unresolved" and not ep.get("alert_raised"):
            diag = diagnostic or "PLATE_MISSING_OR_OBSCURED"
            if _should_alert_unresolved(diag, candidates, plate_text):
                ep["alert_raised"] = True
                anpr_executor.submit(
                    _raise_officer_alert, None, track_id, vehicle_type,
                    diag, evidence_path, _get_active_sector(),
                    duration_sec=ep["latest_elapsed"], fine_amount=None, plate_evidence_path=plate_evidence_path,
                    ocr_text=plate_text,
                )
            else:
                ep["alert_raised"] = True
                logger.info("[ANPR] Track %s: non-blurry unresolved crop (%s); officer alert suppressed.",
                            track_id, diag)
        email_duration = ep["latest_elapsed"]
        _commit_locked(key, ep)

    if sms_status != "pending":
        return

    try:
        sent = send_warning_email(
            email, owner, plate_text, vehicle_type, int(email_duration), evidence_path=evidence_path,
        )
    except Exception:
        logger.exception("Email dispatch raised unexpectedly for track_id=%s.", track_id)
        sent = False
    final_status = "sent" if sent else "failed"

    with _episodes_lock:
        ep = _episodes.get(key)
        if ep is None or ep["generation"] != generation:
            return
        ep["sms_status"] = final_status
        if ep["row_id"] is not None:
            _update_sms_status(ep["row_id"], final_status)


def _handle_dwell_trigger(track_id, cls_id, vehicle_type, native_crop, elapsed_seconds, start_frame, box=None):
    key = (track_id, start_frame)
    with _episodes_lock:
        ep = _episodes.get(key)
        if ep is not None:
            # If vehicle already identified or duplicate, do not re-run OCR
            if ep.get("vehicle") is not None or ep.get("duplicate_of") is not None:
                return
            # If previous OCR is currently running, skip this frame
            if ep.get("ocr_running"):
                return
            ep["ocr_running"] = True
            ep["latest_elapsed"] = int(elapsed_seconds)
            generation = ep["generation"]
            anpr_executor.submit(_process_violation_job, key, generation, track_id, vehicle_type, native_crop, cls_id)
            return

        generation = _session_generation
        _episodes[key] = {
            "generation": generation,
            "box": box,
            "vehicle_type": vehicle_type,
            "ocr_done": False,
            "ocr_running": True,
            "vehicle": None,
            "confidence": "high",
            "plate_text": None,
            "owner": None,
            "email": None,
            "evidence_path": None,
            "annotated_path": None,
            "sms_status": "pending",
            "latest_elapsed": int(elapsed_seconds),
            "row_id": None,
            "duration_written": None,
            "diagnostic": None,
            "alert_raised": False,
        }
    anpr_executor.submit(_process_violation_job, key, generation, track_id, vehicle_type, native_crop, cls_id)


def _handle_dwell_tick(track_id, cls_id, vehicle_type, elapsed_seconds, start_frame):
    key = (track_id, start_frame)
    with _episodes_lock:
        ep = _episodes.get(key)
        if ep is None or ep["generation"] != _session_generation:
            return
        if ep.get("duplicate_of"):
            primary_key = ep["duplicate_of"]
            primary = _episodes.get(primary_key)
            if primary is None or primary["generation"] != _session_generation:
                return
            primary["latest_elapsed"] = max(primary["latest_elapsed"], int(elapsed_seconds))
            _commit_locked(primary_key, primary)
            if primary["row_id"] is not None:
                _snapshot_requests.add(primary_key)
            return
        ep["latest_elapsed"] = int(elapsed_seconds)
        _commit_locked(key, ep)
        if ep["row_id"] is not None:
            _snapshot_requests.add(key)


def _flush_annotated_snapshots(annotated_frame):
    with _episodes_lock:
        if not _snapshot_requests:
            return
        requests_now = []
        for key in list(_snapshot_requests):
            ep = _episodes.get(key)
            if ep is not None and ep["generation"] == _session_generation:
                requests_now.append((key, ep))
        _snapshot_requests.clear()

    for key, ep in requests_now:
        path = os.path.join(EVIDENCE_DIR, f"annotated_track{key[0]}_{key[1]}.jpg")
        try:
            cv2.imwrite(path, annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        except Exception:
            logger.exception("Failed to save annotated snapshot for track %s.", key[0])
            continue
        with _episodes_lock:
            if _episodes.get(key) is ep:
                ep["annotated_path"] = path


def _finalize_session(generation):
    jobs = []
    with _episodes_lock:
        if generation != _session_generation:
            return
        for key, ep in _episodes.items():
            if ep["row_id"] is None or ep["vehicle"] is None or ep.get("duplicate_of"):
                continue
            if ep["sms_status"] == "low_confidence_skipped":
                continue
            duration = ep["duration_written"] or 0
            jobs.append({
                "violation_id": ep["row_id"],
                "plate": ep["plate_text"],
                "owner": ep["owner"] or "Vehicle Owner",
                "email": ep["email"],
                "duration": duration,
                "fine": calculate_fine(duration),
                "image": ep["annotated_path"] or ep["evidence_path"],
            })
    logger.info("[PENALTY] Stream ended: %d penalty notice(s) to send.", len(jobs))
    for job in jobs:
        anpr_executor.submit(_send_penalty_job, job, generation)


def _send_penalty_job(job, generation):
    sent = False
    try:
        sent = send_penalty_notice_email(
            job["email"], job["plate"], job["owner"], job["duration"], job["fine"],
            job["image"], job["violation_id"], pay_url=_pay_link(job["violation_id"]),
        )
    except Exception:
        logger.exception("Penalty notice raised unexpectedly for violation %s.", job["violation_id"])

    if not sent:
        return
    with _episodes_lock:
        if generation != _session_generation:
            return
        try:
            with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
                conn.execute(
                    "UPDATE violations SET penalty_notice_sent = 1 WHERE violation_id = ?",
                    (job["violation_id"],),
                )
                conn.commit()
        except Exception:
            logger.exception("Could not record penalty notice for violation %s.", job["violation_id"])


app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", PAY_LINK_SECRET or "park-alert-secret-key-2026")
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


class LabelledZoneTracker(ZoneTracker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frame_labels = []

    def _maybe_dispatch_anpr(self, track_id, cls_id, vehicle_type, x1, y1, x2, y2, elapsed_seconds, start_frame):
        self.frame_labels.append((track_id, vehicle_type, x1, y1, x2, y2, int(elapsed_seconds)))
        super()._maybe_dispatch_anpr(track_id, cls_id, vehicle_type, x1, y1, x2, y2, elapsed_seconds, start_frame)


def _draw_vehicle_labels(img, labels):
    try:
        font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
        h, w = img.shape[:2]
        for track_id, vehicle_type, x1, y1, x2, y2, elapsed in labels:
            if elapsed >= VIOLATION_THRESHOLD_SECONDS:
                color = (0, 0, 255)
                text = f"ID #{track_id} ({vehicle_type}) | Time: {elapsed}s | PARKING VIOLATION!"
            else:
                color = (0, 255, 255)
                text = f"ID #{track_id} ({vehicle_type}) | Time: {elapsed}s / {VIOLATION_THRESHOLD_SECONDS}s"
            (tw, th), base = cv2.getTextSize(text, font, scale, thick)
            x = max(0, min(int(x1), w - tw - 6))
            label_y = int(y1) - 8 if int(y1) - th - 12 > 0 else int(y1) + th + 16
            cv2.rectangle(img, (x, label_y - th - 4), (x + tw + 6, label_y + base + 2), (0, 0, 0), -1)
            cv2.putText(img, text, (x + 3, label_y), font, scale, color, thick)
    except Exception:
        logger.exception("Could not draw vehicle labels.")


tracker = LabelledZoneTracker(
    on_dwell_trigger=_handle_dwell_trigger,
    on_dwell_tick=_handle_dwell_tick,
    ocr_trigger_seconds=DWELL_OCR_TRIGGER_SECONDS,
)
current_video_path = None
is_streaming = False

output_frame = None
frame_lock = threading.Lock()


def video_processing_worker():
    global current_video_path, tracker, is_streaming, output_frame

    if not current_video_path or not os.path.exists(current_video_path):
        return

    with _episodes_lock:
        session_generation = _session_generation

    cap = cv2.VideoCapture(current_video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_delay = 1.0 / fps
    frame_count = 0

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    target_width = 1280
    target_height = int(target_width * (orig_h / orig_w))

    scale_x = orig_w / float(target_width)
    scale_y = orig_h / float(target_height)

    while cap.isOpened() and is_streaming:
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        tracker.set_frame_context(frame, scale_x=scale_x, scale_y=scale_y)

        frame_resized = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
        tracker.frame_labels = []
        processed_frame = tracker.track_zone_dwell(frame_resized, frame_count, fps=fps)
        _draw_vehicle_labels(processed_frame, tracker.frame_labels)

        _flush_annotated_snapshots(processed_frame)

        _, buffer = cv2.imencode('.jpg', processed_frame, [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY])

        with frame_lock:
            output_frame = buffer.tobytes()

        elapsed = time.time() - start_time
        if frame_delay > elapsed:
            time.sleep(frame_delay - elapsed)

    cap.release()
    is_streaming = False
    _finalize_session(session_generation)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/terminal')
def terminal():
    return render_template('terminal.html')


@app.route('/upload', methods=['POST'])
def upload_video():
    global current_video_path, tracker, is_streaming, output_frame

    req_sector = request.form.get('sector') or session.get('sector')
    if req_sector:
        _set_active_sector(req_sector)

    is_streaming = False
    time.sleep(0.3)

    with frame_lock:
        output_frame = None

    if 'video_file' not in request.files:
        return redirect(url_for('index'))

    file = request.files['video_file']
    if file.filename == '':
        return redirect(url_for('index'))

    _reset_session_violations(clear_db=False)

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)
    current_video_path = filepath

    tracker = LabelledZoneTracker(
        on_dwell_trigger=_handle_dwell_trigger,
        on_dwell_tick=_handle_dwell_tick,
        ocr_trigger_seconds=DWELL_OCR_TRIGGER_SECONDS,
    )

    drawer_script = os.path.join(os.path.dirname(__file__), "core", "roi_drawer.py")
    if os.path.exists(drawer_script):
        try:
            subprocess.run([sys.executable, drawer_script, filepath], check=True)
        except subprocess.CalledProcessError:
            pass

    is_streaming = True
    thread = threading.Thread(target=video_processing_worker, daemon=True)
    thread.start()
    return redirect(url_for('index'))


def generate_frames():
    global output_frame, is_streaming
    while is_streaming:
        with frame_lock:
            if output_frame is None:
                time.sleep(0.01)
                continue
            encoded_bytes = output_frame

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + encoded_bytes + b'\r\n')
        time.sleep(0.03)


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


def _evidence_url(evidence_path):
    if not evidence_path:
        return None
    filename = os.path.basename(str(evidence_path))
    if not filename or not os.path.isfile(os.path.join(EVIDENCE_DIR, filename)):
        return None
    try:
        return url_for('static', filename=f'evidence/{filename}')
    except Exception:
        return f"/static/evidence/{filename}"


def _fetch_violations(limit=100, sector=None):
    where_clause = ""
    params = []
    if sector and str(sector).strip():
        where_clause = "WHERE LOWER(TRIM(vi.sector)) = LOWER(TRIM(?))"
        params.append(str(sector).strip())
    params.append(limit)

    with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""SELECT vi.violation_id, vi.track_id, vi.plate_number, vi.vehicle_type, vi.duration_sec,
                      vi.fine_amount, vi.status, vi.sms_status, vi.evidence_path, vi.timestamp,
                      vi.sector,
                      COALESCE(veh.owner_name, 'Vehicle Owner') AS owner_name,
                      COALESCE(veh.email, 'N/A') AS email
               FROM violations vi
               LEFT JOIN vehicles veh ON
                   REPLACE(REPLACE(UPPER(TRIM(vi.plate_number)), ' ', ''), '-', '') =
                   REPLACE(REPLACE(UPPER(TRIM(veh.plate_number)), ' ', ''), '-', '')
               {where_clause}
               ORDER BY vi.violation_id DESC LIMIT ?""",
            tuple(params),
        ).fetchall()

        if not rows and sector and str(sector).strip():
            rows = conn.execute(
                f"""SELECT vi.violation_id, vi.track_id, vi.plate_number, vi.vehicle_type, vi.duration_sec,
                          vi.fine_amount, vi.status, vi.sms_status, vi.evidence_path, vi.timestamp,
                          vi.sector,
                          COALESCE(veh.owner_name, 'Vehicle Owner') AS owner_name,
                          COALESCE(veh.email, 'N/A') AS email
                   FROM violations vi
                   LEFT JOIN vehicles veh ON
                       REPLACE(REPLACE(UPPER(TRIM(vi.plate_number)), ' ', ''), '-', '') =
                       REPLACE(REPLACE(UPPER(TRIM(veh.plate_number)), ' ', ''), '-', '')
                   ORDER BY vi.violation_id DESC LIMIT ?""",
                (limit,),
            ).fetchall()

    out = []
    for r in rows:
        evidence_path = r["evidence_path"]
        email_val = r["email"] if r["email"] and r["email"] != "N/A" else ""
        out.append({
            "violation_id": r["violation_id"],
            "track_id": r["track_id"],
            "plate_number": r["plate_number"] or "UNKNOWN",
            "owner_name": r["owner_name"] or "Vehicle Owner",
            "email": email_val,
            "vehicle_type": r["vehicle_type"] or "",
            "duration_sec": int(r["duration_sec"] or 0),
            "fine_amount": float(r["fine_amount"]) if r["fine_amount"] is not None else BASE_FINE,
            "status": r["status"] or "UNPAID",
            "sms_status": r["sms_status"] or "pending",
            "timestamp": r["timestamp"],
            "sector": r["sector"] if ("sector" in r.keys() and r["sector"]) else "Station Road Sector",
            "evidence_path": evidence_path,
            "evidence_url": _evidence_url(evidence_path),
            "pay_token": _pay_token(r["violation_id"]),
        })
    return out


UNREADABLE_FEED_LABELS = {
    CAT_BLURRY: "UNREADABLE - BLURRY",
    CAT_NO_PLATE: "UNREADABLE - NO PLATE",
    CAT_WRONG: "UNREADABLE",
}


def _unreadable_feed_rows(sector=None):
    try:
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.row_factory = sqlite3.Row
            sql = ("SELECT id, track_id, vehicle_type, category, duration_sec, fine_amount, timestamp, sector, evidence_path "
                   "FROM officer_alerts WHERE violation_id IS NULL "
                   "AND is_seen = 0 "
                   "AND COALESCE(incident_status, ?) != ?")
            params = [STATUS_PENDING, STATUS_RESOLVED]
            rows = []
            if sector and str(sector).strip():
                sql_sector = sql + " AND LOWER(TRIM(sector)) = LOWER(TRIM(?)) ORDER BY id DESC LIMIT 50"
                rows = conn.execute(sql_sector, tuple(params + [str(sector).strip()])).fetchall()

            if not rows:
                sql_all = sql + " ORDER BY id DESC LIMIT 50"
                rows = conn.execute(sql_all, tuple(params)).fetchall()
    except Exception:
        logger.exception("Could not read unreadable vehicles for the live feed.")
        return []

    out = []
    for r in rows:
        category = r["category"] or CAT_BLURRY
        duration = int(r["duration_sec"] or 20)
        raw_fine = r["fine_amount"] if "fine_amount" in r.keys() else None
        fine = float(raw_fine) if raw_fine is not None else calculate_fine(duration)
        out.append({
            "violation_id": None,
            "incident_id": f"PA-{r['id']}",
            "is_unreadable": True,
            "category": category,
            "track_id": r["track_id"],
            "plate_number": UNREADABLE_FEED_LABELS.get(category, "UNREADABLE - BLURRY"),
            "owner_name": "Unidentified (Awaiting Plate)",
            "email": "",
            "vehicle_type": r["vehicle_type"] or "Motor Vehicle",
            "duration_sec": duration,
            "fine_amount": fine,
            "status": "UNPAID",
            "sms_status": "unresolved",
            "timestamp": r["timestamp"],
            "sector": r["sector"] or "Station Road Sector",
            "evidence_path": r["evidence_path"],
            "evidence_url": _static_evidence_url(r["evidence_path"]),
            "pay_token": "",
        })
    return out


@app.route('/violations_data')
@app.route('/api/violations')
def violations_data():
    try:
        sector = request.args.get('sector')
        if not sector and 'sector' in session:
            sector = session.get('sector')

        unreadable = _unreadable_feed_rows(sector=sector)
        verified = _fetch_violations(sector=sector)

        if not unreadable and not verified and sector:
            unreadable = _unreadable_feed_rows(sector=None)
            verified = _fetch_violations(sector=None)

        # Place new detected plate violations at the top, sorted newest-first
        all_violations = verified + unreadable
        all_violations.sort(key=lambda r: str(r.get("timestamp") or ""), reverse=True)

        return jsonify({"violations": all_violations})
    except Exception:
        logger.exception("Failed to read violations from DB.")
        return jsonify({"violations": []})


@app.route('/api/reset_violations', methods=['POST', 'GET'])
def reset_violations_endpoint():
    """Clear all violation and alert records, resetting the dashboard to 0.
    Preserves registered vehicles and officer logins."""
    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            v_deleted = conn.execute("DELETE FROM violations").rowcount
            a_deleted = conn.execute("DELETE FROM officer_alerts").rowcount
            conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('violations', 'officer_alerts')")
            conn.commit()
            conn.execute("VACUUM")
        with _episodes_lock:
            _episodes.clear()
            _plate_primary.clear()
            _snapshot_requests.clear()
        logger.info("Manual Reset: Cleared %d violations and %d alerts via API.", v_deleted, a_deleted)
        return jsonify({
            "success": True,
            "message": f"Dashboards reset to 0. Cleared {v_deleted} violations and {a_deleted} alerts.",
            "violations_deleted": v_deleted,
            "alerts_deleted": a_deleted,
        })
    except Exception as e:
        logger.exception("Failed to reset violations")
        return jsonify({"success": False, "error": str(e)}), 500


def _pay_token(violation_id) -> str:
    return hmac.new(
        PAY_LINK_SECRET.encode("utf-8"), str(violation_id).encode("utf-8"), hashlib.sha256
    ).hexdigest()[:32]


def _is_tunnel_request() -> bool:
    return bool(request.headers.get("X-Forwarded-For"))


def _pay_token_ok(violation_id) -> bool:
    supplied = request.args.get("t", "")
    if supplied and hmac.compare_digest(supplied, _pay_token(violation_id)):
        return True

    if PAYMENT_SIMULATION and (not _is_tunnel_request() or SIMULATION_ALLOW_UNSIGNED_PUBLIC):
        logger.warning(
            "[SIMULATION] Payment link for violation %s has a missing or wrong token; "
            "allowed because PAYMENT_SIMULATION=1 (%s).",
            violation_id, "tunnel" if _is_tunnel_request() else "localhost",
        )
        return True
    return False


def _pay_link(violation_id) -> str:
    return f"{PUBLIC_BASE_URL}/pay_challan/{violation_id}?t={_pay_token(violation_id)}"


PUBLIC_ENDPOINTS = {"pay_challan", "payment_qr", "pay_fine", "pay_status", "challan_page", "static"}


@app.before_request
def _restrict_public_requests():
    if request.headers.get("X-Forwarded-For") and request.endpoint not in PUBLIC_ENDPOINTS:
        abort(404)


NGROK_MIN_WATCHDOG_SECONDS = 60
NGROK_RECONNECT_COOLDOWN_SECONDS = 60
NGROK_ENDPOINT_LIMIT_PAUSE_SECONDS = 600
_ngrok_state = {"api": None, "port": 5000, "last_attempt": 0.0, "failures": 0, "paused_until": 0.0}
_ngrok_lock = threading.Lock()


def _ngrok_api():
    from pyngrok import ngrok, conf
    _ngrok_state["api"] = ngrok
    cfg = conf.PyngrokConfig(ngrok_path=NGROK_PATH, auth_token=NGROK_AUTHTOKEN or None)
    return ngrok, cfg


def _disconnect_existing_tunnels(ngrok) -> None:
    try:
        for tunnel in ngrok.get_tunnels():
            try:
                ngrok.disconnect(tunnel.public_url)
                logger.info("[TUNNEL] Disconnected leftover tunnel %s", tunnel.public_url)
            except Exception as exc:
                logger.debug("[TUNNEL] Could not disconnect %s: %s", tunnel.public_url, exc)
    except Exception:
        pass


def _open_ngrok_tunnel(port: int) -> str:
    ngrok, cfg = _ngrok_api()
    _disconnect_existing_tunnels(ngrok)
    options = {"domain": NGROK_DOMAIN} if NGROK_DOMAIN else {}
    tunnel = ngrok.connect(port, "http", pyngrok_config=cfg, **options)
    public = tunnel.public_url
    if public.startswith("http://"):
        public = "https://" + public[len("http://"):]
    return public.rstrip("/")


def _stop_ngrok() -> None:
    try:
        ngrok, _ = _ngrok_api()
        _disconnect_existing_tunnels(ngrok)
        ngrok.kill()
    except Exception:
        pass


def _try_reconnect(port: int) -> bool:
    global PUBLIC_BASE_URL
    with _ngrok_lock:
        now = time.monotonic()
        if now < _ngrok_state["paused_until"]:
            return False
        delay = min(NGROK_RECONNECT_COOLDOWN_SECONDS * (2 ** min(_ngrok_state["failures"], 4)), 900)
        if now - _ngrok_state["last_attempt"] < delay:
            return False
        _ngrok_state["last_attempt"] = now

        logger.warning("[TUNNEL] No tunnel found. Reconnecting to %s ...", NGROK_DOMAIN or "a new address")
        try:
            new_url = _open_ngrok_tunnel(port)
        except Exception as exc:
            _ngrok_state["failures"] += 1
            text = str(exc)
            if "324" in text or "endpoints" in text.lower():
                _ngrok_state["paused_until"] = now + NGROK_ENDPOINT_LIMIT_PAUSE_SECONDS
                logger.error(
                    "[TUNNEL] ngrok endpoint limit reached (ERR_NGROK_324). Pausing reconnects for %d minutes. "
                    "Stop every other ngrok process and close other ngrok dashboards.",
                    NGROK_ENDPOINT_LIMIT_PAUSE_SECONDS // 60,
                )
            elif "334" in text or "already online" in text.lower():
                logger.error(
                    "[TUNNEL] Domain %s is online in another ngrok session. Close that session; the watchdog retries.",
                    NGROK_DOMAIN,
                )
            else:
                logger.error("[TUNNEL] Reconnect failed: %s. Next attempt in %ds.", text, delay)
            return False

        _ngrok_state["failures"] = 0
        PUBLIC_BASE_URL = new_url
        logger.info("[TUNNEL] Reconnected. Public URL: %s", new_url)
        return True


def _ngrok_watchdog(port: int) -> None:
    interval = max(NGROK_MIN_WATCHDOG_SECONDS, NGROK_WATCHDOG_SECONDS)
    while True:
        time.sleep(interval)
        try:
            ngrok, _ = _ngrok_api()
            alive = bool(ngrok.get_tunnels())
        except Exception:
            alive = False
        if alive:
            _ngrok_state["failures"] = 0
            continue
        _try_reconnect(port)


def _start_public_tunnel(port: int) -> None:
    global PUBLIC_BASE_URL
    if not NGROK_AUTHTOKEN:
        logger.warning("USE_NGROK=1 but NGROK_AUTHTOKEN is empty. Links will use PUBLIC_BASE_URL=%s", PUBLIC_BASE_URL)
        return
    if NGROK_PATH != "ngrok" and not os.path.exists(NGROK_PATH):
        logger.error("[TUNNEL] ngrok not found at %s. Set NGROK_PATH in .env.", NGROK_PATH)
        return

    _ngrok_state["port"] = port
    try:
        ngrok, _ = _ngrok_api()
        ngrok.kill()
    except Exception:
        pass

    try:
        PUBLIC_BASE_URL = _open_ngrok_tunnel(port)
        _ngrok_state["last_attempt"] = time.monotonic()
        logger.info("[TUNNEL] Public URL: %s  (emails sent from now on use this address)", PUBLIC_BASE_URL)
    except Exception as exc:
        logger.error("[TUNNEL] Could not start ngrok: %s. Links will use PUBLIC_BASE_URL=%s", exc, PUBLIC_BASE_URL)

    atexit.register(_stop_ngrok)

    if NGROK_WATCHDOG_SECONDS > 0:
        threading.Thread(target=_ngrok_watchdog, args=(port,), daemon=True, name="ngrok-watchdog").start()
        logger.info("[TUNNEL] Watchdog on: checks every %ds (minimum %ds).",
                    max(NGROK_MIN_WATCHDOG_SECONDS, NGROK_WATCHDOG_SECONDS), NGROK_MIN_WATCHDOG_SECONDS)
    else:
        logger.info("[TUNNEL] Watchdog off (NGROK_WATCHDOG_SECONDS<=0): single persistent tunnel session.")


def _razorpay_configured():
    if razorpay is None:
        return False
    if not RAZORPAY_KEY_ID.startswith("rzp_") or "YourKey" in RAZORPAY_KEY_ID:
        return False
    return bool(RAZORPAY_KEY_SECRET) and "YourKey" not in RAZORPAY_KEY_SECRET


def _razorpay_client():
    global _rzp_client
    if razorpay is None:
        raise RuntimeError("The razorpay package is not installed. Run: pip install razorpay")
    if _rzp_client is None:
        _rzp_client = razorpay.Client(auth=(RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET))
    return _rzp_client


def _owner_for_plate(plate):
    for v in _fetch_all_vehicles():
        if v["_clean_plate"] == plate:
            return v.get("owner_name") or "Vehicle Owner", v.get("email")
    return "Vehicle Owner", None


def _get_or_create_order(violation, amount_paise):
    if violation.get("razorpay_order_id") and violation.get("razorpay_order_amount") == amount_paise:
        return violation["razorpay_order_id"]

    order = _razorpay_client().order.create({
        "amount": amount_paise,
        "currency": "INR",
        "receipt": f"rcpt_violation_{violation['violation_id']}",
        "payment_capture": 1,
        "notes": {
            "violation_id": str(violation["violation_id"]),
            "plate_number": str(violation["plate_number"]),
        },
    })
    with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
        conn.execute(
            "UPDATE violations SET razorpay_order_id = ?, razorpay_order_amount = ? WHERE violation_id = ?",
            (order["id"], amount_paise, violation["violation_id"]),
        )
        conn.commit()
    logger.info("[PAYMENT] Created Razorpay order %s for violation %s (%d paise).",
                order["id"], violation["violation_id"], amount_paise)
    return order["id"]


def _page(title, body_html, status=200):
    return (
        "<!DOCTYPE html><html><head><meta charset='UTF-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1.0'>"
        f"<title>{html_lib.escape(title)}</title>"
        "<style>body{font-family:Segoe UI,Tahoma,sans-serif;max-width:560px;margin:40px auto;padding:0 16px;color:#222}"
        "table{width:100%;border-collapse:collapse}td{padding:8px;border-bottom:1px solid #eee}"
        "td:first-child{color:#666;width:40%}</style></head><body>"
        f"{body_html}</body></html>",
        status,
    )


@app.route('/pay_challan/<int:violation_id>')
def pay_challan(violation_id):
    v = _get_violation(violation_id)
    if v is None:
        abort(404)
    if not _pay_token_ok(violation_id):
        return _page(
            "Link not valid",
            "<h2>This payment link is not valid</h2>"
            "<p>Please open the link from your penalty email, or contact the traffic office.</p>",
            403,
        )

    fine = float(v["fine_amount"] or BASE_FINE)
    return render_template(
        "payment.html",
        violation={
            "violation_id": v["violation_id"],
            "plate_number": v["plate_number"] or "UNKNOWN",
            "vehicle_type": v["vehicle_type"] or "Vehicle",
            "duration_sec": int(v["duration_sec"] or 0),
            "timestamp": v["timestamp"] or "",
            "status": v["status"],
        },
        fine_text=f"{fine:,.2f}",
        pay_token=request.args.get("t", ""),
        is_paid=v["status"] == "PAID",
        payment_ref=v.get("razorpay_payment_id") or "",
        simulation_enabled=PAYMENT_SIMULATION,
        qr_enabled=bool(UPI_VPA),
        qr_url=url_for("payment_qr", violation_id=violation_id),
        dashboard_url=url_for("index"),
    )


@app.route('/payment_qr/<int:violation_id>')
def payment_qr(violation_id):
    v = _get_violation(violation_id)
    if v is None or not UPI_VPA:
        abort(404)
    fine = float(v["fine_amount"] or BASE_FINE)
    png = _make_upi_qr_png(build_upi_uri(fine, violation_id))
    resp = Response(png, mimetype="image/png")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route('/api/verify_payment', methods=['POST'])
def verify_payment():
    data = request.get_json(silent=True) or request.form.to_dict()
    order_id = (data.get("razorpay_order_id") or "").strip()
    payment_id = (data.get("razorpay_payment_id") or "").strip()
    signature = (data.get("razorpay_signature") or "").strip()
    if not (order_id and payment_id and signature):
        return jsonify(status="error", message="Missing payment details."), 400

    v = _get_violation_by_order(order_id)
    if v is None:
        return jsonify(status="error", message="Unknown order."), 404
    if v["status"] == "PAID":
        return jsonify(status="success", violation_id=v["violation_id"], already_paid=True)

    try:
        _razorpay_client().utility.verify_payment_signature({
            "razorpay_order_id": order_id,
            "razorpay_payment_id": payment_id,
            "razorpay_signature": signature,
        })
    except Exception:
        logger.warning("[PAYMENT] Signature verification failed for order %s.", order_id)
        return jsonify(status="error", message="Payment signature could not be verified."), 400

    try:
        payment = _razorpay_client().payment.fetch(payment_id)
    except Exception:
        logger.exception("[PAYMENT] Could not fetch payment %s from Razorpay.", payment_id)
        return jsonify(status="error", message="Could not confirm the payment with Razorpay."), 502

    expected_paise = _fine_to_paise(v["fine_amount"])
    if (
        payment.get("order_id") != order_id
        or payment.get("status") != "captured"
        or int(payment.get("amount") or 0) != expected_paise
    ):
        logger.warning("[PAYMENT] Payment %s does not match violation %s.", payment_id, v["violation_id"])
        return jsonify(status="error", message="Payment does not match this challan."), 400

    _mark_paid(v["violation_id"], payment_id=payment_id)
    logger.info("[PAYMENT] Violation %s marked PAID (payment %s).", v["violation_id"], payment_id)
    return jsonify(status="success", violation_id=v["violation_id"])


@app.route('/pay_fine/<int:violation_id>', methods=['POST'])
def pay_fine(violation_id):
    if not PAYMENT_SIMULATION:
        return jsonify({"status": "error", "message": "Simulated payments are disabled. Set PAYMENT_SIMULATION=1."}), 403
    v = _get_violation(violation_id)
    if v is None:
        return jsonify({"status": "error", "message": "Violation not found."}), 404
    if not _pay_token_ok(violation_id):
        return jsonify({"status": "error", "message": "This payment link is not valid."}), 403
    if v["status"] == "PAID":
        return jsonify({"status": "success", "already_paid": True,
                        "transaction_id": v.get("razorpay_payment_id") or ""})

    transaction_id = "SIM-" + secrets.token_hex(6).upper()
    try:
        _mark_paid(violation_id, payment_id=transaction_id)
    except Exception:
        logger.exception("[PAYMENT] Could not record simulated payment for violation %s.", violation_id)
        return jsonify({"status": "error", "message": "Could not record the payment. Please try again."}), 500
    logger.info("[PAYMENT] Violation %s settled by simulation (%s).", violation_id, transaction_id)
    return jsonify({"status": "success", "violation_id": violation_id, "transaction_id": transaction_id})


@app.route('/pay_status/<int:violation_id>')
def pay_status(violation_id):
    v = _get_violation(violation_id)
    if v is None or not _pay_token_ok(violation_id):
        return jsonify({"status": "error", "message": "Not found."}), 404
    response = jsonify({"status": v["status"], "transaction_id": v.get("razorpay_payment_id") or ""})
    response.headers["Cache-Control"] = "no-store"
    return response


CHALLAN_NUMBER_PREFIX = "KSP-BLR-2026"


def _vehicles_has_column(column: str) -> bool:
    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            return any(row[1] == column for row in conn.execute("PRAGMA table_info(vehicles)"))
    except Exception:
        return False


def _query_violation_rows(where_sql: str = "", params=()):
    phone_expr = "NULL"
    if _vehicles_has_column("phone_number"):
        phone_expr = "veh.phone_number"
    elif _vehicles_has_column("phone"):
        phone_expr = "veh.phone"
    sql = f"""
        SELECT vi.violation_id, vi.plate_number, vi.vehicle_type, vi.duration_sec, vi.fine_amount,
               vi.status, vi.timestamp, vi.paid_at, vi.razorpay_payment_id, vi.evidence_path,
               COALESCE(veh.owner_name, 'Vehicle Owner') AS owner_name,
               COALESCE(veh.email, 'N/A') AS email,
               {phone_expr} AS phone_number
        FROM violations vi
        LEFT JOIN vehicles veh
               ON REPLACE(REPLACE(UPPER(TRIM(vi.plate_number)), ' ', ''), '-', '') =
                  REPLACE(REPLACE(UPPER(TRIM(veh.plate_number)), ' ', ''), '-', '')
        {where_sql}
        ORDER BY vi.violation_id DESC
    """
    with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def _dashboard_row(r):
    fine = float(r["fine_amount"]) if r["fine_amount"] is not None else BASE_FINE
    email_val = r["email"] if r.get("email") and r["email"] != "N/A" else ""
    return {
        "violation_id": r["violation_id"],
        "plate_number": r["plate_number"] or "UNKNOWN",
        "owner_name": r["owner_name"] or "Vehicle Owner",
        "email": email_val,
        "phone_number": r["phone_number"] or "",
        "sector": r.get("sector") or "Station Road Sector",
        "detection_time": r["timestamp"] or "",
        "paid_at": r["paid_at"] or "",
        "fine_amount": fine,
        "status": r["status"] or "UNPAID",
        "payment_ref": r["razorpay_payment_id"] or "",
    }


@app.route('/unpaid')
def unpaid_page():
    return render_template('unpaid.html')


@app.route('/paid')
def paid_page():
    return render_template('paid.html')


@app.route('/api/unpaid_violations')
def api_unpaid_violations():
    try:
        sector = request.args.get('sector')
        if not sector and 'sector' in session:
            sector = session.get('sector')
        if sector and sector.strip():
            rows = _query_violation_rows(
                "WHERE (vi.status IS NULL OR vi.status != 'PAID') AND LOWER(TRIM(COALESCE(vi.sector, ''))) = LOWER(TRIM(?))",
                (sector.strip(),),
            )
        else:
            rows = _query_violation_rows("WHERE vi.status IS NULL OR vi.status != 'PAID'")
    except Exception:
        logger.exception("Failed to read unpaid violations.")
        return jsonify(status="error", message="Could not read violations."), 500
    return jsonify({"violations": [_dashboard_row(r) for r in rows]})


@app.route('/api/paid_violations')
def api_paid_violations():
    try:
        sector = request.args.get('sector')
        if not sector and 'sector' in session:
            sector = session.get('sector')
        if sector and sector.strip():
            rows = _query_violation_rows(
                "WHERE vi.status = 'PAID' AND LOWER(TRIM(COALESCE(vi.sector, ''))) = LOWER(TRIM(?))",
                (sector.strip(),),
            )
        else:
            rows = _query_violation_rows("WHERE vi.status = 'PAID'")
    except Exception:
        logger.exception("Failed to read paid violations.")
        return jsonify(status="error", message="Could not read violations."), 500
    return jsonify({"violations": [_dashboard_row(r) for r in rows]})


@app.route('/challan/<int:violation_id>')
def challan_page(violation_id):
    rows = _query_violation_rows("WHERE vi.violation_id = ?", (violation_id,))
    if not rows:
        abort(404)
    r = rows[0]
    fine = float(r["fine_amount"]) if r["fine_amount"] is not None else BASE_FINE
    email_val = r["email"] if r.get("email") and r["email"] != "N/A" else ""
    c = {
        "violation_id": violation_id,
        "challan_no": f"{CHALLAN_NUMBER_PREFIX}-{violation_id}",
        "timestamp": r["timestamp"] or "",
        "plate_number": r["plate_number"] or "UNKNOWN",
        "owner_name": r["owner_name"] or "Vehicle Owner",
        "phone_number": r["phone_number"] or "",
        "sector": r.get("sector") or "Station Road Sector",
        "email": email_val,
        "duration_sec": int(r["duration_sec"] or 0),
        "fine_text": f"{fine:,.2f}",
        "status": r["status"] or "UNPAID",
        "paid_at": r["paid_at"] or "",
        "payment_ref": r["razorpay_payment_id"] or "",
        "pay_url": f"/pay_challan/{violation_id}?t={_pay_token(violation_id)}",
        "evidence_url": _evidence_url(r["evidence_path"]),
    }
    return render_template('challan.html', c=c)


@app.route('/api/send_reminder/<int:violation_id>', methods=['POST'])
def api_send_reminder(violation_id):
    rows = _query_violation_rows("WHERE vi.violation_id = ?", (violation_id,))
    if not rows:
        return jsonify(status="error", message="Violation not found."), 404
    r = rows[0]
    if (r["status"] or "UNPAID") == "PAID":
        return jsonify(status="error", message="This challan is already paid."), 409
    email_val = r["email"] if r.get("email") and r["email"] != "N/A" else ""
    if not email_val:
        return jsonify(status="error", message="No contact email is on record for this vehicle."), 422

    fine = r["fine_amount"] if r["fine_amount"] is not None else BASE_FINE
    try:
        sent = send_reminder_email(
            to_email=email_val,
            plate_number=r["plate_number"] or "UNKNOWN",
            owner_name=r["owner_name"] or "Vehicle Owner",
            fine_amount=fine,
            violation_id=violation_id,
            evidence_path=r["evidence_path"],
            pay_url=_pay_link(violation_id),
        )
    except Exception:
        logger.exception("Reminder for violation %s raised unexpectedly.", violation_id)
        sent = False
    if not sent:
        return jsonify(status="error",
                       message="The reminder email could not be sent. Check the connection and try again."), 502

    logger.info("[REMINDER] Reminder sent for violation %s.", violation_id)
    return jsonify({"status": "success", "message": "Reminder email dispatched successfully"})


@app.route('/api/send_paid_receipt/<int:violation_id>', methods=['POST'])
def api_send_paid_receipt(violation_id):
    rows = _query_violation_rows("WHERE vi.violation_id = ?", (violation_id,))
    if not rows:
        return jsonify(status="error", message="Violation not found."), 404
    r = rows[0]
    if (r["status"] or "UNPAID") != "PAID":
        return jsonify({"status": "error", "message": "This violation has not been paid yet."}), 400
    email_val = r["email"] if r.get("email") and r["email"] != "N/A" else ""
    if not email_val:
        return jsonify({"status": "error", "message": "No contact email on file for this vehicle."}), 422

    fine = r["fine_amount"] if r["fine_amount"] is not None else BASE_FINE
    try:
        sent = send_paid_challan_email(
            to_email=email_val,
            plate_number=r["plate_number"] or "UNKNOWN",
            owner_name=r["owner_name"] or "Vehicle Owner",
            fine_amount=fine,
            violation_id=violation_id,
            transaction_id=r["razorpay_payment_id"] or "",
            evidence_path=r["evidence_path"],
        )
    except Exception:
        logger.exception("Paid receipt for violation %s raised unexpectedly.", violation_id)
        sent = False
    if not sent:
        return jsonify(status="error",
                       message="The receipt could not be sent. Check the connection and try again."), 502

    logger.info("[RECEIPT] Paid receipt emailed for violation %s.", violation_id)
    return jsonify({"status": "success", "message": "Paid challan receipt emailed successfully."})


@app.route('/razorpay/webhook', methods=['POST'])
def razorpay_webhook():
    if not RAZORPAY_WEBHOOK_SECRET:
        return jsonify({"status": "error", "message": "Webhook secret not configured."}), 503

    body = request.get_data()
    signature = request.headers.get("X-Razorpay-Signature", "")
    expected = hmac.new(RAZORPAY_WEBHOOK_SECRET.encode("utf-8"), body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature):
        logger.warning("Razorpay webhook rejected: bad signature.")
        return jsonify({"status": "error"}), 400

    event = request.get_json(silent=True) or {}
    if event.get("event") != "payment.captured":
        return jsonify({"status": "ignored"}), 200

    payment = event.get("payload", {}).get("payment", {}).get("entity", {})
    order_id = payment.get("order_id")
    v = _get_violation_by_order(order_id) if order_id else None
    if v is None:
        return jsonify({"status": "ignored"}), 200
    if int(payment.get("amount") or 0) != _fine_to_paise(v["fine_amount"]):
        logger.warning("Razorpay webhook: amount mismatch for violation %s -- not marking PAID.", v["violation_id"])
        return jsonify({"status": "amount_mismatch"}), 200

    if _mark_paid(v["violation_id"], payment_id=payment.get("id")):
        logger.info("[PAYMENT] Violation %s marked PAID via webhook.", v["violation_id"])
    return jsonify({"status": "ok"}), 200


@app.route('/api/register_vehicle', methods=['POST'])
def api_register_vehicle():
    data = request.get_json(silent=True) or request.form.to_dict() or {}
    plate_raw = str(data.get("plate_number") or "").strip()
    owner = str(data.get("owner_name") or "").strip()
    email = str(data.get("email") or "").strip()
    phone = str(data.get("phone_number") or "").strip()

    clean_p = re.sub(r"[^A-Z0-9]", "", plate_raw.upper())
    if not clean_p or len(clean_p) < 4:
        return jsonify(status="error", message="Invalid plate number. Must contain valid alphanumeric characters."), 400
    if not owner:
        return jsonify(status="error", message="Owner name is required."), 400
    if not email or "@" not in email:
        return jsonify(status="error", message="A valid contact email is required."), 400

    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS vehicles (
                    vehicle_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_number TEXT UNIQUE NOT NULL,
                    owner_name TEXT NOT NULL,
                    phone_number TEXT,
                    email TEXT NOT NULL
                )"""
            )
            existing_id = None
            for r_id, stored_p in conn.execute("SELECT vehicle_id, plate_number FROM vehicles"):
                if re.sub(r"[^A-Z0-9]", "", str(stored_p).upper()) == clean_p:
                    existing_id = r_id
                    break

            if existing_id is not None:
                conn.execute(
                    "UPDATE vehicles SET plate_number = ?, owner_name = ?, phone_number = ?, email = ? WHERE vehicle_id = ?",
                    (clean_p, owner, phone, email, existing_id),
                )
                v_id = existing_id
                action = "updated"
            else:
                cur = conn.execute(
                    "INSERT INTO vehicles (plate_number, owner_name, phone_number, email) VALUES (?, ?, ?, ?)",
                    (clean_p, owner, phone, email),
                )
                v_id = cur.lastrowid
                action = "registered"
            conn.commit()

        logger.info("[VEHICLE REG] %s vehicle_id=%s plate=%s owner=%s", action, v_id, clean_p, owner)
        return jsonify(status="success", message=f"Vehicle {clean_p} {action} successfully.", vehicle_id=v_id, plate=clean_p)
    except Exception as exc:
        logger.exception("Failed to register vehicle.")
        return jsonify(status="error", message=f"Database error: {str(exc)}"), 500


@app.route('/api/vehicles', methods=['GET'])
def api_get_vehicles():
    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT vehicle_id, plate_number, owner_name, phone_number, email FROM vehicles ORDER BY vehicle_id DESC").fetchall()
            return jsonify(status="success", vehicles=[dict(r) for r in rows])
    except Exception as exc:
        logger.exception("Failed to query vehicles.")
        return jsonify(status="error", vehicles=[], message=str(exc)), 500


@app.route('/api/signup', methods=['POST'])
def api_signup():
    data = request.get_json(silent=True) or request.form or {}
    name = (data.get("name") or "").strip()
    pin = str(data.get("pin") or data.get("passcode") or "").strip()
    sector = (data.get("sector") or data.get("area") or "").strip()
    email = (data.get("email") or "").strip()

    if not name or not pin or not sector or not email:
        return jsonify(
            status="error",
            message="All fields (name, pin, sector, email) are required."
        ), 400

    pin_hash = hashlib.sha256(pin.encode("utf-8")).hexdigest()

    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            conn.row_factory = sqlite3.Row
            existing = conn.execute(
                "SELECT id FROM officers WHERE LOWER(TRIM(email)) = LOWER(TRIM(?))",
                (email,),
            ).fetchone()
            if existing:
                return jsonify(
                    status="error",
                    message="Email is already registered."
                ), 409

            cur = conn.execute(
                "INSERT INTO officers (name, pin_hash, sector, email) VALUES (?, ?, ?, ?)",
                (name, pin_hash, sector, email),
            )
            conn.commit()
            officer_id = cur.lastrowid

        officer_payload = {
            "id": officer_id,
            "name": name,
            "sector": sector,
            "email": email,
        }
        session["officer"] = officer_payload
        session["sector"] = sector
        _set_active_sector(sector)
        _set_active_officer(officer_payload)

        logger.info("[AUTH] Officer '%s' registered for sector '%s' (%s).", name, sector, email)
        return jsonify(
            status="success",
            message="Officer account successfully registered.",
            officer=officer_payload,
        ), 200
    except Exception:
        logger.exception("Failed to register officer in DB.")
        return jsonify(status="error", message="Database error during registration."), 500


@app.route('/api/login', methods=['POST'])
def api_login():
    data = request.get_json(silent=True) or request.form or {}
    pin = str(data.get("pin") or data.get("passcode") or "").strip()
    sector = (data.get("sector") or data.get("area") or "").strip()

    if not pin or not sector:
        return jsonify(
            status="error",
            message="Passcode and sector are required."
        ), 400

    pin_hash = hashlib.sha256(pin.encode("utf-8")).hexdigest()

    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            conn.row_factory = sqlite3.Row
            officers_matching_pin = conn.execute(
                "SELECT id, name, sector, email FROM officers WHERE pin_hash = ?",
                (pin_hash,),
            ).fetchall()

        if not officers_matching_pin:
            return jsonify(
                status="error",
                message="Access Denied: Invalid Passcode or Unauthorized Sector Assignment"
            ), 401

        norm_sector = sector.strip().lower()
        matched_officer = None
        for off in officers_matching_pin:
            if (off["sector"] or "").strip().lower() == norm_sector:
                matched_officer = off
                break

        if not matched_officer:
            logger.warning("[AUTH] Jurisdiction violation attempt: PIN matched officer, but sector '%s' is unauthorized.", sector)
            return jsonify(
                status="error",
                message="Access Denied: Invalid Passcode or Unauthorized Sector Assignment"
            ), 401

        officer_payload = {
            "name": matched_officer["name"],
            "sector": matched_officer["sector"],
            "email": matched_officer["email"],
        }
        session["officer"] = officer_payload
        session["sector"] = matched_officer["sector"]
        _set_active_sector(matched_officer["sector"])
        _set_active_officer(officer_payload)

        logger.info("[AUTH] Officer '%s' successfully logged in for sector '%s'.", matched_officer["name"], matched_officer["sector"])
        return jsonify(
            status="success",
            message="Authentication successful.",
            officer=officer_payload,
        ), 200
    except Exception:
        logger.exception("Failed during officer login.")
        return jsonify(status="error", message="Database error during authentication."), 500


@app.route('/api/sync_officer', methods=['POST'])
def api_sync_officer():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email") or "").strip().lower()
    sector = str(data.get("sector") or "").strip()
    if not email or not sector:
        return jsonify(status="error", message="email and sector are required."), 400
    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            row = conn.execute(
                """SELECT name, email, sector FROM officers
                   WHERE LOWER(TRIM(email)) = ? AND LOWER(TRIM(sector)) = LOWER(TRIM(?))""",
                (email, sector),
            ).fetchone()
    except Exception:
        logger.exception("Database error during officer sync.")
        return jsonify(status="error", message="Database error."), 500
    if row is None:
        return jsonify(status="error", message="Officer is not registered for this sector."), 403
    _set_active_officer({"name": row[0], "email": row[1], "sector": row[2]})
    _set_active_sector(row[2])
    return jsonify(status="success", officer={"name": row[0], "sector": row[2]}), 200


@app.route('/api/logout', methods=['GET', 'POST'])
def api_logout():
    session.pop("officer", None)
    session.pop("sector", None)
    _clear_active_officer()
    return jsonify(status="success", message="Logged out successfully."), 200


@app.route('/api/current_officer', methods=['GET'])
def api_current_officer():
    officer = session.get("officer")
    if officer:
        return jsonify(status="success", officer=officer, logged_in=True), 200
    return jsonify(status="error", message="No active officer session.", logged_in=False), 401


@app.route('/api/unseen_alerts', methods=['GET'])
def api_unseen_alerts():
    sector = request.args.get('sector') or session.get('sector')
    try:
        sql = ("SELECT id, violation_id, track_id, vehicle_type, reason, evidence_url, sector, timestamp, is_seen, "
               "duration_sec, fine_amount FROM officer_alerts WHERE is_seen = 0")
        params = []
        if sector and str(sector).strip():
            sql += " AND LOWER(TRIM(sector)) = LOWER(TRIM(?))"
            params.append(str(sector).strip())
        sql += " ORDER BY id DESC LIMIT 50"
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, tuple(params)).fetchall()
        return jsonify({"alerts": [dict(r) for r in rows]})
    except Exception:
        logger.exception("Failed to read unseen officer alerts.")
        return jsonify({"alerts": [], "message": "Could not read alerts."}), 500


def _send_resolved_notice_job(row_id, plate, owner, email, vehicle_type, duration, evidence_path):
    duration_int = int(duration)
    sent = False
    try:
        if duration_int >= VIOLATION_THRESHOLD_SECONDS:
            fine = calculate_fine(duration_int)
            sent = send_penalty_notice_email(
                email, plate, owner, duration_int, fine,
                evidence_path, row_id, pay_url=_pay_link(row_id),
            )
            if sent:
                with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
                    conn.execute(
                        "UPDATE violations SET penalty_notice_sent = 1 WHERE violation_id = ?",
                        (row_id,),
                    )
                    conn.commit()
        else:
            sent = send_warning_email(email, owner, plate, vehicle_type, duration_int, evidence_path=evidence_path)
    except Exception:
        logger.exception("Notice job raised for verified violation %s.", row_id)
        sent = False
    _update_sms_status(row_id, "sent" if sent else "failed")


@app.route('/api/resolve_alert/<int:alert_id>', methods=['POST'])
def api_resolve_alert(alert_id):
    data = request.get_json(silent=True) or {}
    plate = re.sub(r"[^A-Z0-9]", "", str(data.get("plate_number") or "").upper())
    if not plate:
        return jsonify(status="error", message="plate_number is required."), 400
    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            conn.row_factory = sqlite3.Row
            alert = conn.execute("SELECT * FROM officer_alerts WHERE id = ?", (alert_id,)).fetchone()
            if alert is None:
                return jsonify(status="error", message="Alert not found."), 404
            if alert["is_seen"]:
                return jsonify(status="error", message="This alert is already closed."), 409
            veh = conn.execute(
                """SELECT owner_name, email FROM vehicles
                   WHERE REPLACE(REPLACE(UPPER(TRIM(plate_number)), ' ', ''), '-', '') = ?""",
                (plate,),
            ).fetchone()
    except Exception:
        logger.exception("Database error while resolving alert %s.", alert_id)
        return jsonify(status="error", message="Database error."), 500
    if veh is None:
        return jsonify(status="error", message="Plate not found in registered vehicles database"), 404

    with _episodes_lock:
        primary = _plate_primary.get(plate)
        if primary is not None and primary in _episodes:
            return jsonify(status="error",
                           message="This plate already has a notice in the current session."), 409

    duration = max(int(alert["duration_sec"] or VIOLATION_THRESHOLD_SECONDS), VIOLATION_THRESHOLD_SECONDS)
    fine = float(calculate_fine(duration))
    row_id = _insert_violation_row(
        alert["track_id"], plate, alert["vehicle_type"], duration, fine,
        alert["evidence_path"], "pending", sector=alert["sector"],
    )
    if row_id is None:
        return jsonify(status="error", message="Could not record the violation."), 500
    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            conn.execute(
                """UPDATE officer_alerts
                   SET is_seen = 1, violation_id = ?, incident_status = 'Resolved', contact_status = 'Notice Sent'
                   WHERE id = ? AND is_seen = 0""",
                (row_id, alert_id),
            )
            conn.commit()
    except Exception:
        logger.exception("Could not close alert %s after verification.", alert_id)

    owner = veh["owner_name"] or "Vehicle Owner"
    anpr_executor.submit(_send_resolved_notice_job, row_id, plate, owner, veh["email"],
                         alert["vehicle_type"], duration, alert["evidence_path"])
    logger.info("[RESOLVE] Alert %s verified as %s; violation %s created, notice queued.", alert_id, plate, row_id)
    return jsonify(status="success", message="Verified. Notice is being sent.",
                   violation_id=row_id, plate_number=plate, owner=owner), 200


@app.route('/api/mark_alert_seen/<int:alert_id>', methods=['POST'])
def api_mark_alert_seen(alert_id):
    try:
        with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
            cur = conn.execute("UPDATE officer_alerts SET is_seen = 1 WHERE id = ?", (alert_id,))
            conn.commit()
            changed = cur.rowcount
        if changed == 0:
            return jsonify(status="error", message="Alert not found."), 404
        return jsonify(status="success", message="Notice marked as seen.", alert_id=alert_id), 200
    except Exception:
        logger.exception("Failed to mark alert %s as seen.", alert_id)
        return jsonify(status="error", message="Database error."), 500


@app.route('/unreadable')
def unreadable_page():
    return render_template('unreadable.html')


def _decision_options_payload():
    def convert(rules):
        return [{"value": name, "status": status, "contact": contact} for name, (status, contact) in rules.items()]
    return {
        CAT_NO_PLATE: convert(NO_PLATE_DECISIONS),
        CAT_BLURRY: convert(BLURRY_DECISIONS),
        CAT_WRONG: convert(PLATE_ISSUE_DECISIONS),
    }


def _incident_to_dict(r) -> dict:
    keys = r.keys()

    def get(name, default=None):
        return r[name] if name in keys and r[name] is not None else default

    evidence_url = get("evidence_url")
    return {
        "id": r["id"],
        "incident_id": f"PA-{r['id']}",
        "track_id": get("track_id"),
        "vehicle_type": get("vehicle_type") or "Motor Vehicle",
        "category": get("category", CAT_NO_PLATE),
        "reason": get("reason", ""),
        "reason_label": REASON_LABELS.get(get("reason", ""), get("reason", "") or "Unknown"),
        "original_ocr_text": get("original_ocr_text", ""),
        "manual_plate_number": get("manual_plate_number", ""),
        "is_manual_entry": bool(get("is_manual_entry", 0)),
        "incident_status": get("incident_status", STATUS_PENDING),
        "contact_status": get("contact_status", CONTACT_NOT_ELIGIBLE),
        "verification_decision": get("verification_decision", ""),
        "officer_remarks": get("officer_remarks", ""),
        "verified_by": get("verified_by", ""),
        "verified_at": get("verified_at", ""),
        "timestamp": get("timestamp", ""),
        "sector": get("sector", ""),
        "duration_sec": get("duration_sec"),
        "is_seen": bool(get("is_seen", 0)),
        "evidence_url": evidence_url,
        "full_evidence_url": _static_evidence_url(get("evidence_path")) or evidence_url,
    }


def _incident_counts(conn, sector=None) -> dict:
    sql = "SELECT COALESCE(category, ?) AS cat, COALESCE(incident_status, ?) AS st, COUNT(*) AS n FROM officer_alerts"
    params = [CAT_NO_PLATE, STATUS_PENDING]
    if sector and str(sector).strip():
        sql += " WHERE LOWER(TRIM(sector)) = LOWER(TRIM(?))"
        params.append(str(sector).strip())
    sql += " GROUP BY cat, st"
    counts = {"no_plate": 0, "blurry": 0, "wrong": 0, "total": 0, "pending": 0}
    key_for = {CAT_NO_PLATE: "no_plate", CAT_BLURRY: "blurry", CAT_WRONG: "wrong"}
    for cat, st, n in conn.execute(sql, tuple(params)).fetchall():
        counts[key_for.get(cat, "no_plate")] += n
        counts["total"] += n
        if st == STATUS_PENDING:
            counts["pending"] += n
    return counts


def _incident_matches_search(d: dict, query: str) -> bool:
    q = re.sub(r"\s+", "", str(query or "").lower()).lstrip("#")
    if not q:
        return True
    if re.match(r"^pa-?\d*$", q):
        return d["incident_id"].lower().startswith("pa-" + q[2:].lstrip("-"))
    if q.startswith("trk") or q.startswith("track"):
        digits = re.sub(r"[^0-9]", "", q)
        return bool(digits) and str(d["track_id"]) == str(int(digits))
    if q.isdigit():
        return str(d["id"]) == str(int(q)) or str(d["track_id"]) == str(int(q))
    plates = f"{d['original_ocr_text']} {d['manual_plate_number']}".lower()
    return q in re.sub(r"\s+", "", plates)


@app.route('/api/unreadable_incidents', methods=['GET'])
def api_unreadable_incidents():
    sector = request.args.get('sector') or session.get('sector')
    category = (request.args.get('category') or '').strip()
    status = (request.args.get('status') or '').strip()
    search = (request.args.get('search') or '').strip()
    category = {"no_plate": CAT_NO_PLATE, "blurry": CAT_BLURRY, "wrong": CAT_WRONG}.get(category.lower(), category)
    if category.lower() in ("", "all"):
        category = ""
    if status.lower() in ("", "all"):
        status = ""
    if category and category not in INCIDENT_CATEGORIES:
        return jsonify(status="error", message="Unknown category."), 400
    if status and status not in INCIDENT_STATUSES:
        return jsonify(status="error", message="Unknown status."), 400

    try:
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.row_factory = sqlite3.Row
            counts = _incident_counts(conn, sector)
            if counts["total"] == 0 and sector and str(sector).strip():
                counts = _incident_counts(conn, None)
            if request.args.get('counts_only'):
                return jsonify({"counts": counts})
            sql = "SELECT * FROM officer_alerts WHERE 1=1"
            params = []
            rows = []
            if sector and str(sector).strip():
                sql_sec = sql + " AND LOWER(TRIM(sector)) = LOWER(TRIM(?))"
                params_sec = [str(sector).strip()]
                if category:
                    sql_sec += " AND COALESCE(category, ?) = ?"
                    params_sec += [CAT_NO_PLATE, category]
                if status:
                    sql_sec += " AND COALESCE(incident_status, ?) = ?"
                    params_sec += [STATUS_PENDING, status]
                sql_sec += " ORDER BY id DESC LIMIT 500"
                rows = conn.execute(sql_sec, tuple(params_sec)).fetchall()

            if not rows:
                params = []
                if category:
                    sql += " AND COALESCE(category, ?) = ?"
                    params += [CAT_NO_PLATE, category]
                if status:
                    sql += " AND COALESCE(incident_status, ?) = ?"
                    params += [STATUS_PENDING, status]
                sql += " ORDER BY id DESC LIMIT 500"
                rows = conn.execute(sql, tuple(params)).fetchall()
        incidents = [_incident_to_dict(r) for r in rows]
        if search:
            incidents = [i for i in incidents if _incident_matches_search(i, search)]
        return jsonify({"incidents": incidents, "counts": counts, "decision_options": _decision_options_payload()})
    except Exception:
        logger.exception("Failed to read unreadable incidents.")
        return jsonify(status="error", incidents=[], message="Could not read incidents."), 500


def _acknowledging_officer():
    officer = session.get("officer") or {}
    if not (officer.get("name") or officer.get("email")):
        officer = _get_active_officer()
    if not (officer.get("name") or officer.get("email")):
        return None
    return {
        "name": str(officer.get("name") or "").strip(),
        "email": str(officer.get("email") or "").strip(),
        "sector": str(officer.get("sector") or "").strip(),
    }


@app.route('/api/acknowledge_incident/<int:alert_id>', methods=['POST'])
def api_acknowledge_incident(alert_id):
    officer = _acknowledging_officer()
    if officer is None:
        return jsonify(status="error", message="Sign in as an officer to acknowledge incidents."), 401

    data = request.get_json(silent=True) or {}
    decision = str(data.get("verification_decision") or "").strip()
    remarks = str(data.get("officer_remarks") or "").strip()
    manual_input = str(data.get("manual_plate_number") or "")
    if len(remarks) > OFFICER_REMARKS_MAX:
        return jsonify(status="error", message=f"Officer remarks are limited to {OFFICER_REMARKS_MAX} characters."), 400

    sector = request.args.get('sector') or session.get('sector') or officer["sector"]
    identity = f"{officer['name']} ({officer['email']})" if officer["name"] and officer["email"] \
        else (officer["name"] or officer["email"])
    incident_label = f"PA-{alert_id}"

    send_notice = False
    notice_owner = notice_email = ""
    notice_skip = ""
    notice_job = None
    violation_id = None

    try:
        with closing(sqlite3.connect(DB_PATH, timeout=30.0, isolation_level=None)) as conn:
            conn.row_factory = sqlite3.Row
            alert = conn.execute("SELECT * FROM officer_alerts WHERE id = ?", (alert_id,)).fetchone()
            if alert is None:
                return jsonify(status="error", message=f"Incident {incident_label} was not found."), 404
            if False and officer["sector"] and alert["sector"] and \
                    officer["sector"].lower() != str(alert["sector"]).strip().lower():
                return jsonify(status="error", message="This incident belongs to another sector."), 403

            category = alert["category"] or CAT_NO_PLATE
            if category == CAT_NO_PLATE:
                rules = NO_PLATE_DECISIONS
            elif category == CAT_BLURRY:
                rules = BLURRY_DECISIONS
            else:
                rules = PLATE_ISSUE_DECISIONS
            if decision not in rules:
                return jsonify(status="error", message="Select a valid verification option for this incident."), 400
            new_status, new_contact = rules[decision]
            new_category = CAT_WRONG if decision in (DECISION_TRANSFER_UNREADABLE, "Still unreadable after verification") else category

            manual_plate = None
            if decision == DECISION_CORRECT_PLATE:
                manual_plate = re.sub(r"[^A-Z0-9]", "", manual_input.upper())
                manual_plate = re.sub(r"O(?=\d{3}$)", "0", manual_plate)
                # First check if the entered plate matches an already registered vehicle
                known = conn.execute(
                    """SELECT owner_name, email, plate_number FROM vehicles
                       WHERE REPLACE(REPLACE(UPPER(TRIM(plate_number)), ' ', ''), '-', '') = ? LIMIT 1""",
                    (manual_plate,),
                ).fetchone()
                if known:
                    manual_plate = re.sub(r"[^A-Z0-9]", "", str(known["plate_number"]).upper())
                else:
                    broad_plate_re = re.compile(r"^([A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{1,5}|[0-9]{2}BH[0-9]{4}[A-Z]{1,2})$")
                    if not (INDIAN_PLATE_RE.match(manual_plate) or broad_plate_re.match(manual_plate)):
                        norm = normalize_indian_plate(manual_plate)
                        if norm and (INDIAN_PLATE_RE.match(norm) or broad_plate_re.match(norm)):
                            manual_plate = norm
                        else:
                            return jsonify(status="error",
                                           message="Enter a valid vehicle registration number (e.g. KA71M0929)."), 400
                if known is None:
                    # Fallback lookup in registered vehicles (handling permutations, digit confusions)
                    all_vehs = conn.execute("SELECT owner_name, email, plate_number FROM vehicles").fetchall()
                    for v_row in all_vehs:
                        v_clean = re.sub(r"[^A-Z0-9]", "", str(v_row["plate_number"]).upper())
                        if len(v_clean) == len(manual_plate):
                            diffs = [(x, y) for x, y in zip(manual_plate, v_clean) if x != y]
                            if (sorted(manual_plate) == sorted(v_clean) and len(diffs) <= 2) or                                (len(diffs) <= 2 and all(_is_known_confusion(x, y) for x, y in diffs)):
                                known = v_row
                                break

                new_contact = CONTACT_OWNER_IDENTIFIED if known else CONTACT_AWAITING
                if known and str(known["email"] or "").strip():
                    send_notice = True
                    notice_owner = known["owner_name"] or "Vehicle Owner"
                    notice_email = str(known["email"]).strip()
                elif known:
                    notice_skip = "no_email"
                else:
                    notice_skip = "not_registered"

            now = time.strftime("%Y-%m-%d %H:%M:%S")
            conn.execute("BEGIN IMMEDIATE")
            try:
                current = conn.execute("SELECT * FROM officer_alerts WHERE id = ?", (alert_id,)).fetchone()
                previous_status = current["incident_status"] or STATUS_PENDING

                if decision == DECISION_CORRECT_PLATE:
                    notice_duration = max(int(current["duration_sec"] or VIOLATION_THRESHOLD_SECONDS),
                                          VIOLATION_THRESHOLD_SECONDS)
                    notice_fine = float(calculate_fine(notice_duration))

                    # Check if a violation record already exists for this alert or track
                    cur_v = None
                    if current["violation_id"]:
                        cur_v = conn.execute("SELECT * FROM violations WHERE violation_id = ?", (current["violation_id"],)).fetchone()
                    if not cur_v and current["track_id"]:
                        cur_v = conn.execute("SELECT * FROM violations WHERE track_id = ? ORDER BY violation_id DESC LIMIT 1", (current["track_id"],)).fetchone()

                    already_dispatched = (
                        previous_status == STATUS_RESOLVED
                        and (current["contact_status"] or "") == CONTACT_NOTICE_SENT
                        and (current["manual_plate_number"] or "") == (manual_plate or "")
                        and (current["officer_remarks"] or "") == remarks
                        and cur_v is not None
                        and cur_v["sms_status"] == "sent"
                    )
                    if already_dispatched:
                        conn.execute("ROLLBACK")
                        return jsonify(status="error", duplicate=True,
                                       message=f"This verification was already recorded and notice dispatched for Incident {incident_label}."), 409

                    if cur_v:
                        violation_id = cur_v["violation_id"]
                        conn.execute(
                            """UPDATE violations
                               SET plate_number = ?, sms_status = ?, duration_sec = MAX(duration_sec, ?), fine_amount = MAX(fine_amount, ?)
                               WHERE violation_id = ?""",
                            (manual_plate, "pending" if send_notice else "unregistered", notice_duration, notice_fine, violation_id),
                        )
                    else:
                        cur = conn.execute(
                            """INSERT INTO violations
                               (track_id, plate_number, vehicle_type, duration_sec, fine_amount, status,
                                sms_status, evidence_path, timestamp, sector)
                               VALUES (?, ?, ?, ?, ?, 'UNPAID', ?, ?, ?, ?)""",
                            (current["track_id"], manual_plate, current["vehicle_type"], notice_duration,
                             notice_fine, "pending" if send_notice else "unregistered",
                             current["evidence_path"], now,
                             current["sector"] or "Station Road Sector"),
                        )
                        violation_id = cur.lastrowid

                    new_status = STATUS_RESOLVED
                    new_contact = CONTACT_NOTICE_SENT if send_notice else (CONTACT_OWNER_IDENTIFIED if known else CONTACT_AWAITING)
                    if send_notice:
                        notice_job = (violation_id, manual_plate, notice_owner, notice_email,
                                      current["vehicle_type"], notice_duration, current["evidence_path"])

                    with _episodes_lock:
                        for ep_k, ep_v in _episodes.items():
                            if ep_k[0] == current["track_id"]:
                                ep_v["plate_text"] = manual_plate
                                ep_v["owner"] = notice_owner
                                ep_v["email"] = notice_email
                                ep_v["sms_status"] = "sent" if send_notice else "unregistered"
                                ep_v["row_id"] = violation_id
                                _plate_primary[manual_plate] = ep_k

                conn.execute(
                    """UPDATE officer_alerts
                       SET category = ?, is_seen = 1, incident_status = ?, contact_status = ?, verification_decision = ?,
                           officer_remarks = ?, manual_plate_number = ?, is_manual_entry = ?,
                           verified_by = ?, verified_at = ?, violation_id = COALESCE(?, violation_id)
                       WHERE id = ?""",
                    (new_category, new_status, new_contact, decision, remarks, manual_plate,
                     1 if manual_plate else 0, identity, now, violation_id, alert_id),
                )
                conn.execute(
                    """INSERT INTO incident_audit_log
                       (incident_id, officer_identity, verification_decision, officer_remarks,
                        previous_status, updated_status, manual_plate_number, verified_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (alert_id, identity, decision, remarks, previous_status, new_status, manual_plate, now),
                )
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

            updated = conn.execute("SELECT * FROM officer_alerts WHERE id = ?", (alert_id,)).fetchone()
            counts = _incident_counts(conn, sector)
            incident = _incident_to_dict(updated)
    except Exception:
        logger.exception("Failed to acknowledge incident %s.", alert_id)
        return jsonify(status="error", message="Database error while saving the verification."), 500

    if notice_job is not None:
        anpr_executor.submit(_send_resolved_notice_job, *notice_job)

    message = f"Incident {incident_label} successfully acknowledged. Officer verification has been recorded."
    if notice_job is not None:
        message = (f"Incident {incident_label} verified. {manual_plate} is a registered vehicle: the violation "
                   f"was recorded and statutory penalty notice is being dispatched to {notice_email}.")
    elif notice_skip == "not_registered":
        message = (f"Incident {incident_label} verified. {manual_plate} is not in the registered vehicles "
                   f"database, so the verification was recorded and no notice was sent.")
    elif notice_skip == "already_noticed":
        message = (f"Incident {incident_label} verified. {manual_plate} already has a notice in this session, "
                   f"so no second notice was sent.")
    elif notice_skip == "no_email":
        message = (f"Incident {incident_label} verified. {manual_plate} is registered but has no e-mail on "
                   f"file, so no notice was sent.")

    logger.info("[ACK] %s by %s: '%s' -> %s / %s (notice=%s, skip=%s)", incident_label, identity, decision,
                new_status, new_contact, notice_job is not None, notice_skip or "-")
    return jsonify(
        status="success",
        message=message,
        notice_sent=notice_job is not None,
        violation_id=violation_id,
        incident=incident,
        counts=counts,
    ), 200


_retire_stale_alerts()


if __name__ == '__main__':
    if USE_NGROK:
        _start_public_tunnel(5000)
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False, threaded=True)