"""
notifier.py
-----------
Sends alerts through multiple channels:
  - Server-Sent Events (SSE) → browser push
  - Browser Web Notification API (via SSE trigger)
  - Windows toast notification
  - Email (SMTP)
  - Telegram Bot

Configure email/Telegram by setting environment variables or editing DEFAULTS below.
"""

import os
import queue
import threading
import smtplib
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime

logger = logging.getLogger(__name__)

# ── Configuration (override via environment variables) ────────────────────
TELEGRAM_TOKEN   = os.getenv("TELEGRAM_TOKEN", "")       # "123456:ABC-..."
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")     # "-100123456789"

SMTP_HOST        = os.getenv("SMTP_HOST",     "smtp.gmail.com")
SMTP_PORT        = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER        = os.getenv("SMTP_USER",     "")         # your@gmail.com
SMTP_PASSWORD    = os.getenv("SMTP_PASSWORD", "")         # Gmail app password
SMTP_TO          = os.getenv("SMTP_TO",       "")         # recipient@email.com

# ── SSE event queue (one per connected browser client) ─────────────────────
# A list of queues — one per active SSE subscriber
_sse_clients: list[queue.Queue] = []
_sse_lock = threading.Lock()


def register_sse_client() -> queue.Queue:
    q = queue.Queue(maxsize=50)
    with _sse_lock:
        _sse_clients.append(q)
    return q


def unregister_sse_client(q: queue.Queue):
    with _sse_lock:
        if q in _sse_clients:
            _sse_clients.remove(q)


def _push_sse(data: str):
    """Push a message to all connected SSE clients."""
    with _sse_lock:
        dead = []
        for q in _sse_clients:
            try:
                q.put_nowait(data)
            except queue.Full:
                dead.append(q)
        for q in dead:
            _sse_clients.remove(q)


# ── Windows toast ─────────────────────────────────────────────────────────

def _send_toast(title: str, message: str):
    try:
        from win10toast import ToastNotifier
        ToastNotifier().show_toast(title, message, duration=5, threaded=True)
    except ImportError:
        try:
            # Fallback: plyer
            from plyer import notification
            notification.notify(title=title, message=message, timeout=5)
        except Exception:
            pass  # toast not critical
    except Exception as e:
        logger.debug(f"[Toast] {e}")


# ── Email ──────────────────────────────────────────────────────────────────

def _send_email(subject: str, body: str):
    if not (SMTP_USER and SMTP_PASSWORD and SMTP_TO):
        return
    try:
        msg = MIMEMultipart()
        msg["From"]    = SMTP_USER
        msg["To"]      = SMTP_TO
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))

        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
            server.starttls()
            server.login(SMTP_USER, SMTP_PASSWORD)
            server.send_message(msg)
        logger.info("[Email] Alert sent.")
    except Exception as e:
        logger.warning(f"[Email] Failed: {e}")


# ── Telegram ───────────────────────────────────────────────────────────────

def _send_telegram(message: str):
    if not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
        return
    try:
        import urllib.request, urllib.parse, json
        url  = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        data = urllib.parse.urlencode({
            "chat_id":    TELEGRAM_CHAT_ID,
            "text":       message,
            "parse_mode": "HTML"
        }).encode()
        req  = urllib.request.Request(url, data=data)
        urllib.request.urlopen(req, timeout=5)
        logger.info("[Telegram] Alert sent.")
    except Exception as e:
        logger.warning(f"[Telegram] Failed: {e}")


def _send_telegram_photo(photo_path: str, caption: str):
    """Send a snapshot photo to Telegram."""
    if not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
        return
    if not os.path.exists(photo_path):
        _send_telegram(caption)
        return
    try:
        import urllib.request, urllib.parse
        import mimetypes
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"

        with open(photo_path, "rb") as f:
            photo_data = f.read()

        boundary = "----VisionMonitorBoundary"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="chat_id"\r\n\r\n'
            f"{TELEGRAM_CHAT_ID}\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="caption"\r\n\r\n'
            f"{caption}\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="photo"; filename="snapshot.jpg"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n"
        ).encode() + photo_data + f"\r\n--{boundary}--\r\n".encode()

        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
        )
        urllib.request.urlopen(req, timeout=10)
        logger.info("[Telegram] Photo sent.")
    except Exception as e:
        logger.warning(f"[Telegram photo] Failed: {e}")


# ── Main dispatcher ────────────────────────────────────────────────────────

def send_alert(event: dict):
    """
    Dispatch an alert through all configured channels.
    event dict keys: camera_id, camera_label, location, subject_id, status, heart_rate, snapshot, timestamp
    """
    cam      = event.get("camera_id", "?")
    label    = event.get("camera_label", cam)
    loc      = event.get("location", "Unknown Location")
    subj     = event.get("subject_id", "?")
    hr       = event.get("heart_rate", "?")
    snapshot = event.get("snapshot", "")
    ts       = event.get("timestamp", datetime.now().strftime("%H:%M:%S"))

    title   = f"⚠️ Patient Alert — {label} ({loc})"
    message = f"Subject #{subj} detected as ABNORMAL\nHR: {hr} bpm\nCamera: {label}\nLocation: {loc}\nTime: {ts}"
    short   = f"Subj #{subj} | {label} ({loc}) | {hr} bpm | {ts}"

    # 1. SSE → browser notification
    import json
    _push_sse(json.dumps({
        "camera_id":    cam,
        "camera_label": label,
        "location":     loc,
        "subject_id":   subj,
        "heart_rate":   hr,
        "timestamp":    ts,
        "snapshot":     f"/snapshots/{os.path.basename(snapshot)}" if snapshot else ""
    }))

    # Run slow channels in background threads so Flask doesn't block
    def _background():
        # 2. Windows toast
        _send_toast(title, short)

        # 3. Email
        _send_email(title, message)

        # 4. Telegram (with photo if available)
        if snapshot and os.path.exists(snapshot):
            _send_telegram_photo(snapshot, f"<b>{title}</b>\n{short}")
        else:
            _send_telegram(f"<b>{title}</b>\n{message}")

    threading.Thread(target=_background, daemon=True).start()
