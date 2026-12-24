"""Dual Telegram + Gmail SMTP SSL alerts and zero-server Telegram /add link intake."""

from __future__ import annotations

import logging
import re
import smtplib
import ssl
from email.message import EmailMessage
from typing import Any, Optional

import httpx

from core.config import Settings, get_settings, is_configured_value

logger = logging.getLogger(__name__)

_YOUTUBE_URL_RE = re.compile(
    r"(https?://(?:www\.|m\.)?(?:youtube\.com/(?:watch\?[^\s]+|shorts/[^\s]+|live/[^\s]+)|youtu\.be/[^\s]+))",
    re.IGNORECASE,
)

_LEVEL_PREFIX = {
    "INFO": "[INFO]",
    "WARN": "[WARN]",
    "WARNING": "[WARN]",
    "ERROR": "[ERROR]",
    "CRITICAL": "[ALERT]",
}


def _redact(text: str, secret: str | None) -> str:
    clean = str(text).strip().replace("\n", " ")[:300]
    if secret and secret in clean:
        clean = clean.replace(secret, "[REDACTED]")
    return clean


def send_telegram_message(
    text: str,
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
    settings: Optional[Settings] = None,
    reply_to_message_id: Optional[int] = None,
) -> bool:
    """Send a Telegram bot message; gracefully return False if unconfigured."""
    cfg = settings or get_settings()
    token = bot_token if bot_token is not None else cfg.telegram_bot_token
    target_chat = chat_id if chat_id is not None else cfg.telegram_chat_id

    if not is_configured_value(token) or not is_configured_value(target_chat):
        return False

    assert token is not None and target_chat is not None
    payload: dict[str, Any] = {
        "chat_id": target_chat,
        "text": text[:4000],
        "disable_web_page_preview": True,
    }
    if reply_to_message_id is not None:
        payload["reply_to_message_id"] = reply_to_message_id

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json=payload,
            )
            if resp.status_code >= 400:
                logger.warning(
                    "Telegram sendMessage failed (HTTP %s): %s",
                    resp.status_code,
                    _redact(resp.text, token),
                )
                return False
        return True
    except Exception as exc:
        logger.warning("Telegram sendMessage error: %s", _redact(str(exc), token))
        return False


def send_email_alert(
    title: str,
    message: str,
    level: str = "INFO",
    settings: Optional[Settings] = None,
) -> bool:
    """Send an alert via Gmail SMTP SSL (smtp.gmail.com:465); skip gracefully if unset."""
    cfg = settings or get_settings()
    sender = cfg.alert_email_from
    password = cfg.alert_email_app_password
    recipient = cfg.alert_email_to

    if (
        not is_configured_value(sender)
        or not is_configured_value(password)
        or not is_configured_value(recipient)
    ):
        return False

    assert sender is not None and password is not None and recipient is not None
    prefix = _LEVEL_PREFIX.get(level.upper(), "[INFO]")
    msg = EmailMessage()
    msg["Subject"] = f"ClipForge-OS {prefix} {title}"
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content(f"{title}\n{'=' * 48}\n\n{message}\n")

    try:
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20, context=context) as smtp:
            smtp.login(sender, password)
            smtp.send_message(msg)
        return True
    except Exception as exc:
        logger.warning("Gmail SMTP alert failed: %s", _redact(str(exc), password))
        return False


def send_alert(
    title: str,
    message: str,
    level: str = "INFO",
    settings: Optional[Settings] = None,
) -> dict[str, bool]:
    """Dispatch a formatted alert to all configured channels (Telegram + Gmail)."""
    cfg = settings or get_settings()
    prefix = _LEVEL_PREFIX.get(level.upper(), "[INFO]")
    telegram_body = f"{prefix} {title}\n\n{message}"

    tg_ok = send_telegram_message(telegram_body, settings=cfg)
    email_ok = send_email_alert(title=title, message=message, level=level, settings=cfg)
    return {"telegram": tg_ok, "email": email_ok}


def extract_youtube_url(text: str) -> Optional[str]:
    """Extract a YouTube URL from `/add <url>` or bare pasted message text."""
    if not text:
        return None
    stripped = text.strip()
    if stripped.lower().startswith("/add"):
        stripped = stripped[4:].strip()
    match = _YOUTUBE_URL_RE.search(stripped)
    if not match:
        return None
    return match.group(1).rstrip(").,;!?")


def sync_telegram_links(
    supabase_client: Any,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Poll Telegram getUpdates, enqueue /add YouTube links in strict FIFO, answer /status."""
    cfg = settings or get_settings()
    token = cfg.telegram_bot_token
    auth_chat_id = str(cfg.telegram_chat_id or "").strip()

    result: dict[str, Any] = {
        "skipped": False,
        "processed_updates": 0,
        "added_urls": [],
        "duplicate_urls": [],
        "status_replies": 0,
        "ignored_unauthorized": 0,
    }
    if not is_configured_value(token) or not is_configured_value(auth_chat_id):
        result["skipped"] = True
        return result

    assert token is not None
    state = supabase_client.get_system_state("last_telegram_update_id") or {}
    last_update_id = int(state.get("update_id") or 0)
    offset = last_update_id + 1 if last_update_id > 0 else 0

    params: dict[str, Any] = {"timeout": 0, "allowed_updates": '["message"]'}
    if offset > 0:
        params["offset"] = offset

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(
                f"https://api.telegram.org/bot{token}/getUpdates",
                params=params,
            )
            if resp.status_code >= 400:
                logger.warning(
                    "Telegram getUpdates failed (HTTP %s): %s",
                    resp.status_code,
                    _redact(resp.text, token),
                )
                return result
            data = resp.json()
    except Exception as exc:
        logger.warning("Telegram getUpdates error: %s", _redact(str(exc), token))
        return result

    updates = data.get("result") or []
    max_update_id = last_update_id

    for update in updates:
        update_id = int(update.get("update_id") or 0)
        if update_id > max_update_id:
            max_update_id = update_id

        msg = update.get("message") or {}
        chat = msg.get("chat") or {}
        incoming_chat_id = str(chat.get("id") or "").strip()
        msg_id = msg.get("message_id")
        text = str(msg.get("text") or "").strip()

        # Strictly ignore unauthorized users/chats.
        if incoming_chat_id != auth_chat_id:
            result["ignored_unauthorized"] += 1
            continue

        result["processed_updates"] += 1
        lower = text.lower()

        if lower.startswith("/status"):
            pending_clips = supabase_client.count_pending_queue_clips()
            sources = supabase_client.get_active_or_queued_source_videos()
            active = next((s for s in sources if s.status == "ACTIVE"), None)
            queued_count = sum(1 for s in sources if s.status == "QUEUED")
            interval_h = cfg.post_interval_hours or cfg.default_post_interval_hours
            runway_h = pending_clips * interval_h
            active_label = (
                f"{active.title or active.youtube_url} (id={active.id}, clips={active.total_clips_generated})"
                if active
                else "None"
            )
            reply = (
                "ClipForge-OS Live Status\n"
                f"Pending clips : {pending_clips} (~{runway_h}h runway @ {interval_h}h)\n"
                f"Active video  : {active_label}\n"
                f"Queued videos : {queued_count}"
            )
            send_telegram_message(reply, settings=cfg, reply_to_message_id=msg_id)
            result["status_replies"] += 1
            continue

        yt_url = extract_youtube_url(text)
        if yt_url:
            record, created, position = supabase_client.enqueue_source_video(yt_url)
            if created:
                result["added_urls"].append(yt_url)
                send_telegram_message(
                    f"Added to FIFO queue at position #{position}\n{yt_url}",
                    settings=cfg,
                    reply_to_message_id=msg_id,
                )
            else:
                result["duplicate_urls"].append(yt_url)
                status_note = (
                    f"QUEUED at position #{position}"
                    if record.status == "QUEUED"
                    else f"status={record.status}"
                )
                send_telegram_message(
                    f"Already in source_videos ({status_note}):\n{yt_url}",
                    settings=cfg,
                    reply_to_message_id=msg_id,
                )

    if max_update_id > last_update_id:
        supabase_client.set_system_state(
            "last_telegram_update_id",
            {"update_id": max_update_id},
        )

    return result
