"""
alerts.py - send new job matches by email and/or Telegram.

Configure alerts in the app's "6 · Alerts" tab first, then run:

    python alerts.py              # check once and send (use with cron / Task Scheduler)
    python alerts.py --daemon     # keep running, repeating every N hours

Secrets come from environment variables (or a .env file):
    SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, SMTP_FROM
    TELEGRAM_BOT_TOKEN
    RAPIDAPI_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY
"""

import argparse
import html
import os
import smtplib
import ssl
import time
from email.message import EmailMessage

import requests

import core
import db

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def env_status() -> dict:
    """Which alert-related settings are present (for display in the UI)."""
    smtp_ok = all(os.getenv(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD"))
    return {
        "Email (SMTP_*)": smtp_ok,
        "Telegram (TELEGRAM_BOT_TOKEN)": bool(os.getenv("TELEGRAM_BOT_TOKEN")),
        "RapidAPI key": bool(os.getenv("RAPIDAPI_KEY")),
        "Adzuna keys": bool(os.getenv("ADZUNA_APP_ID") and os.getenv("ADZUNA_APP_KEY")),
    }


# --------------------------------------------------------------------------
# Senders
# --------------------------------------------------------------------------
def send_email(to: str, subject: str, text: str, html_body: str | None = None):
    host = os.getenv("SMTP_HOST")
    port = int(os.getenv("SMTP_PORT", "587"))
    user = os.getenv("SMTP_USER")
    password = os.getenv("SMTP_PASSWORD")
    sender = os.getenv("SMTP_FROM", user or "")
    if not (host and user and password and to):
        raise RuntimeError("Email not configured: set SMTP_HOST, SMTP_USER, SMTP_PASSWORD and a recipient.")

    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, sender, to
    msg.set_content(text)
    if html_body:
        msg.add_alternative(html_body, subtype="html")

    ctx = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(host, port, context=ctx, timeout=30) as s:
            s.login(user, password)
            s.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=30) as s:
            s.starttls(context=ctx)
            s.login(user, password)
            s.send_message(msg)


def send_telegram(chat_id: str, text_html: str):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not (token and chat_id):
        raise RuntimeError("Telegram not configured: set TELEGRAM_BOT_TOKEN and a chat id.")
    # Telegram messages are limited to 4096 characters: split on blank lines.
    chunks, cur = [], ""
    for block in text_html.split("\n\n"):
        if len(cur) + len(block) + 2 > 3800 and cur:
            chunks.append(cur)
            cur = ""
        cur += block + "\n\n"
    if cur.strip():
        chunks.append(cur)
    for chunk in chunks:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=20,
                          json={"chat_id": chat_id, "text": chunk.strip(), "parse_mode": "HTML",
                                "disable_web_page_preview": True})
        if not r.ok:
            raise RuntimeError(f"Telegram error {r.status_code}: {r.text[:200]}")


def send_all(cfg: dict, subject: str, text: str, html_body=None, tg_html=None):
    """Send via every configured channel. Returns (channels_ok, error_messages)."""
    ok, errors = [], []
    if cfg.get("email_to"):
        try:
            send_email(cfg["email_to"], subject, text, html_body)
            ok.append("email")
        except Exception as e:
            errors.append(f"Email: {e}")
    if cfg.get("telegram_chat_id"):
        try:
            send_telegram(cfg["telegram_chat_id"], tg_html or html.escape(text))
            ok.append("telegram")
        except Exception as e:
            errors.append(f"Telegram: {e}")
    if not cfg.get("email_to") and not cfg.get("telegram_chat_id"):
        errors.append("No email address or Telegram chat id is set in the alert settings.")
    return ok, errors


# --------------------------------------------------------------------------
# Message formatting
# --------------------------------------------------------------------------
def format_jobs(jobs: list[dict]):
    text_lines, html_rows, tg_rows = [], [], []
    for j in jobs:
        meta = " · ".join(x for x in [j["company"], j["location"], j["salary"]] if x)
        text_lines.append(f"[{j['score']}%] {j['title']}\n  {meta}\n  {j['url']}")
        u = html.escape(j["url"], quote=True)
        t, m = html.escape(j["title"]), html.escape(meta)
        html_rows.append(f"<li><b>{j['score']}%</b> – <a href='{u}'>{t}</a><br><small>{m} "
                         f"· {html.escape(j['source'])}</small></li>")
        tg_rows.append(f"<b>{j['score']}%</b> – <a href=\"{u}\">{t}</a>\n{m}")
    text = f"{len(jobs)} new job match(es):\n\n" + "\n\n".join(text_lines)
    html_body = f"<h3>{len(jobs)} new job match(es)</h3><ul>{''.join(html_rows)}</ul>"
    tg = f"<b>{len(jobs)} new job match(es)</b>\n\n" + "\n\n".join(tg_rows)
    return text, html_body, tg


# --------------------------------------------------------------------------
# One alert run
# --------------------------------------------------------------------------
def run_once(keys: dict | None = None) -> dict:
    cfg = db.load_alert_config()
    profile, resume_text = db.load_profile()
    if not cfg:
        return {"error": "No alert settings saved yet (open the Alerts tab in the app)."}
    if not profile:
        return {"error": "No saved profile. Analyze your resume in the app first."}

    titles = [t.strip() for t in cfg.get("titles", "").split(",") if t.strip()]
    filters = {"country": core.COUNTRIES[cfg.get("country_name", "Pakistan")],
               "days": cfg.get("days", 3), "remote": cfg.get("remote", "Any")}
    jobs, errors = core.search_jobs(titles, cfg.get("location", ""), filters,
                                    cfg.get("sources", list(core.CONNECTORS)), keys)
    jobs = core.score_jobs(jobs, profile, resume_text)

    candidates = [j for j in jobs if j["score"] >= cfg.get("min_score", 40)]
    seen = db.seen_urls(j["url"] for j in candidates)
    fresh = [j for j in candidates if j["url"] not in seen][:cfg.get("max_jobs", 10)]
    result = {"searched": len(jobs), "new": len(fresh), "sent_via": [], "errors": errors}
    if not fresh:
        return result

    text, html_body, tg = format_jobs(fresh)
    ok, send_errors = send_all(cfg, f"{len(fresh)} new job matches", text, html_body, tg)
    result["sent_via"], result["errors"] = ok, errors + send_errors
    if ok:  # only mark as seen if somebody actually received them
        db.mark_seen(j["url"] for j in fresh)
    return result


def main():
    ap = argparse.ArgumentParser(description="ResumeJobMatch alerts")
    ap.add_argument("--daemon", action="store_true", help="repeat forever")
    args = ap.parse_args()

    while True:
        try:
            print(time.strftime("%Y-%m-%d %H:%M"), run_once())
        except Exception as e:
            print("Alert run failed:", e)
        if not args.daemon:
            break
        hours = db.load_alert_config().get("interval_hours", 24)
        time.sleep(max(1, hours) * 3600)


if __name__ == "__main__":
    main()
