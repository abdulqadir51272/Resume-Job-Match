"""
ResumeJobMatch - Streamlit + Groq
---------------------------------
Upload a resume -> Groq extracts structured data -> jobs are fetched from
legal APIs/feeds -> jobs are scored and ranked against the resume.

Run:  streamlit run app.py
"""

import io
import json
import os
import re
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
from groq import Groq

import alerts
import db
from core import CONNECTORS, COUNTRIES, parse_date, score_jobs, search_jobs

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
st.set_page_config(page_title="ResumeJobMatch", page_icon="🎯", layout="wide")

GROQ_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-120b"]
STATUSES = ["Saved", "Applied", "Interview", "Offer", "Rejected"]


def secret(name: str, default: str = "") -> str:
    """Read a key from env vars or .streamlit/secrets.toml."""
    if os.getenv(name):
        return os.getenv(name)
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
def init_state():
    defaults = {
        "resume_text": "",
        "profile": None,
        "jobs": [],
        "errors": [],
        "tracker": {},     # url -> {"job": dict, "status": str}
        "hidden": set(),
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


init_state()

if not st.session_state.get("db_loaded"):
    _prof, _txt = db.load_profile()
    if _prof:
        st.session_state.profile, st.session_state.resume_text = _prof, _txt
    st.session_state.tracker = db.load_tracker()
    st.session_state.db_loaded = True

# --------------------------------------------------------------------------
# Groq helpers
# --------------------------------------------------------------------------
def get_client() -> Groq | None:
    key = st.session_state.get("groq_key") or secret("GROQ_API_KEY")
    return Groq(api_key=key) if key else None


def llm(messages, json_mode=False, temperature=0.2, max_tokens=2000):
    client = get_client()
    if client is None:
        raise RuntimeError("Add your Groq API key in the sidebar first.")
    kwargs = dict(
        model=st.session_state.get("model", GROQ_MODELS[0]),
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content


def llm_json(messages, **kw) -> dict:
    raw = llm(messages, json_mode=True, **kw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        return json.loads(m.group(0)) if m else {}


# --------------------------------------------------------------------------
# Resume reading + parsing
# --------------------------------------------------------------------------
def extract_text(uploaded) -> str:
    name = uploaded.name.lower()
    data = uploaded.getvalue()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    if name.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        return "\n".join(parts)
    return data.decode("utf-8", errors="ignore")


PARSE_PROMPT = """You are an expert resume parser. Extract the resume into JSON with EXACTLY these keys:
{
  "name": str, "email": str, "phone": str, "location": str,
  "summary": str (2-3 sentences),
  "seniority": "intern|junior|mid|senior|lead|executive",
  "years_experience": number,
  "skills": [str]  (technical + tools, deduplicated, max 40),
  "soft_skills": [str],
  "job_titles": [str]  (titles held, most recent first),
  "suggested_search_titles": [str]  (3 job titles this person should search for),
  "industries": [str],
  "education": [str],
  "certifications": [str],
  "languages": [str]
}
Use "" or [] when something is missing. Never invent facts. Return JSON only."""


def parse_resume(text: str) -> dict:
    return llm_json(
        [{"role": "system", "content": PARSE_PROMPT},
         {"role": "user", "content": text[:12000]}],
        temperature=0, max_tokens=2500,
    )


# --------------------------------------------------------------------------
# API keys + AI match explanation (search and scoring live in core.py)
# --------------------------------------------------------------------------
def api_keys() -> dict:
    return {
        "rapid": secret("RAPIDAPI_KEY") or st.session_state.get("rapid_key", ""),
        "adzuna_id": secret("ADZUNA_APP_ID") or st.session_state.get("adzuna_id", ""),
        "adzuna_key": secret("ADZUNA_APP_KEY") or st.session_state.get("adzuna_key", ""),
    }


def explain_job(job: dict, profile: dict):
    """Ask Groq for missing skills + a one-line reason (used on the top jobs only)."""
    prompt = (
        "Compare this candidate with the job. Return JSON: "
        '{"missing_skills": [up to 6 important skills the job asks for that the candidate lacks], '
        '"reason": "one sentence explaining the fit"}.\n\n'
        f"CANDIDATE: skills={profile.get('skills')}, titles={profile.get('job_titles')}, "
        f"years={profile.get('years_experience')}\n\n"
        f"JOB: {job['title']} at {job['company']}\n{job['description'][:2500]}"
    )
    data = llm_json([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=400)
    job["missing"] = data.get("missing_skills", [])[:6]
    job["reason"] = data.get("reason", "")


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("🎯 ResumeJobMatch")
    st.subheader("API keys")
    st.text_input("Groq API key", type="password", key="groq_key",
                  help="Free key at console.groq.com")
    st.selectbox("Groq model", GROQ_MODELS, key="model")
    with st.expander("Job source keys (optional)"):
        st.text_input("RapidAPI key (JSearch)", type="password", key="rapid_key")
        st.text_input("Adzuna app id", key="adzuna_id")
        st.text_input("Adzuna app key", type="password", key="adzuna_key")
        st.caption("Remotive and Arbeitnow need no key.")
    st.divider()
    if st.button("🗑️ Delete all my data"):
        db.wipe()
        for k in ["resume_text", "profile", "jobs", "errors", "tracker", "hidden"]:
            st.session_state.pop(k, None)
        init_state()
        st.success("Session data cleared.")
    st.caption("Your profile and tracker are saved locally in jobmatch.db. Resume text is sent only to Groq for analysis.")

st.title("Find jobs that match your resume")
tab_resume, tab_search, tab_results, tab_tracker, tab_ai, tab_alerts = st.tabs(
    ["1 · Resume", "2 · Search", "3 · Results", "4 · Tracker", "5 · AI tools", "6 · Alerts"])

# --------------------------------------------------------------------------
# Tab 1: Resume
# --------------------------------------------------------------------------
with tab_resume:
    up = st.file_uploader("Upload resume (PDF, DOCX, TXT, max 5 MB)", type=["pdf", "docx", "txt"])
    if up and st.button("Analyze resume", type="primary"):
        if up.size > 5 * 1024 * 1024:
            st.error("File is larger than 5 MB.")
        else:
            try:
                with st.spinner("Reading and analyzing your resume..."):
                    text = extract_text(up)
                    if len(text.strip()) < 100:
                        st.error("Could not read enough text. Scanned PDFs need OCR - "
                                 "please upload a text-based PDF or DOCX.")
                    else:
                        st.session_state.resume_text = text
                        st.session_state.profile = parse_resume(text)
                        st.success("Resume analyzed. Review and edit the details below.")
            except Exception as e:
                st.error(f"Failed: {e}")

    p = st.session_state.profile
    if p:
        c1, c2 = st.columns(2)
        p["name"] = c1.text_input("Name", p.get("name", ""))
        p["location"] = c2.text_input("Location", p.get("location", ""))
        p["summary"] = st.text_area("Summary", p.get("summary", ""), height=90)
        c3, c4 = st.columns(2)
        p["years_experience"] = c3.number_input("Years of experience", 0.0, 60.0,
                                                float(p.get("years_experience") or 0), 0.5)
        levels = ["intern", "junior", "mid", "senior", "lead", "executive"]
        p["seniority"] = c4.selectbox("Seniority", levels,
                                      index=levels.index(p.get("seniority")) if p.get("seniority") in levels else 2)

        def list_field(label, key):
            val = st.text_area(label, ", ".join(p.get(key, [])), height=70)
            p[key] = [x.strip() for x in val.split(",") if x.strip()]

        list_field("Skills (comma separated)", "skills")
        list_field("Job titles held", "job_titles")
        list_field("Suggested search titles", "suggested_search_titles")
        list_field("Education", "education")
        list_field("Certifications", "certifications")
        list_field("Languages", "languages")
        st.session_state.profile = p
        db.save_profile(p, st.session_state.resume_text)

# --------------------------------------------------------------------------
# Tab 2: Search
# --------------------------------------------------------------------------
with tab_search:
    p = st.session_state.profile
    if not p:
        st.info("Upload and analyze your resume first.")
    else:
        titles_default = ", ".join(p.get("suggested_search_titles") or p.get("job_titles", [])[:3])
        titles_in = st.text_input("Job titles to search (comma separated)", titles_default)
        c1, c2, c3 = st.columns(3)
        loc = c1.text_input("City / location", p.get("location", ""))
        country_name = c2.selectbox("Country", list(COUNTRIES))
        remote = c3.selectbox("Work mode", ["Any", "Remote only", "On-site only"])
        c4, c5 = st.columns(2)
        days = c4.selectbox("Posted within", [1, 3, 7, 14, 30], index=2,
                            format_func=lambda d: "24 hours" if d == 1 else f"{d} days")
        sources = c5.multiselect("Sources", list(CONNECTORS), default=list(CONNECTORS))
        explain_n = st.slider("AI-explain the top N matches (uses Groq)", 0, 15, 8)

        if st.button("🔍 Find jobs", type="primary"):
            titles = [t.strip() for t in titles_in.split(",") if t.strip()]
            if not titles or not sources:
                st.warning("Enter at least one job title and one source.")
            else:
                filters = {"country": COUNTRIES[country_name], "days": days, "remote": remote}
                with st.spinner("Searching job sources..."):
                    jobs, errors = search_jobs(titles, loc, filters, sources, api_keys())
                    jobs = score_jobs(jobs, p, st.session_state.resume_text)
                with st.spinner("Generating AI match explanations..."):
                    for j in jobs[:explain_n]:
                        try:
                            explain_job(j, p)
                        except Exception as e:
                            errors.append(f"AI explanation: {e}")
                            break
                st.session_state.jobs, st.session_state.errors = jobs, errors
                st.success(f"Found {len(jobs)} jobs. Open the Results tab.")

        for e in st.session_state.errors:
            st.warning(e)

# --------------------------------------------------------------------------
# Tab 3: Results
# --------------------------------------------------------------------------
with tab_results:
    jobs = [j for j in st.session_state.jobs if j["url"] not in st.session_state.hidden]
    if not jobs:
        st.info("No results yet. Run a search first.")
    else:
        f1, f2, f3, f4 = st.columns(4)
        min_score = f1.slider("Min score", 0, 100, 20)
        srcs = sorted({j["source"] for j in jobs})
        pick = f2.multiselect("Source", srcs, default=srcs)
        only_remote = f3.checkbox("Remote only")
        sort_by = f4.selectbox("Sort by", ["Match score", "Newest"])

        shown = [j for j in jobs if j["score"] >= min_score and j["source"] in pick
                 and (j["remote"] or not only_remote)]
        if sort_by == "Newest":
            shown.sort(key=lambda j: parse_date(j["posted"]) or datetime(1970, 1, 1, tzinfo=timezone.utc),
                       reverse=True)
        st.caption(f"Showing {len(shown)} of {len(jobs)} jobs")

        for i, j in enumerate(shown[:100]):
            badge = "🟢" if j["score"] >= 70 else "🟡" if j["score"] >= 40 else "🔴"
            with st.expander(f"{badge} {j['score']}%  ·  {j['title']}  ·  {j['company']}"):
                st.markdown(f"**{j['location'] or 'N/A'}**{' · 🏠 Remote' if j['remote'] else ''}"
                            f"{' · 💰 ' + j['salary'] if j['salary'] else ''}  \n"
                            f"Source: `{j['source']}` · Posted: {j['posted'][:10] or 'n/a'}")
                if j["reason"]:
                    st.info(j["reason"])
                if j["matched"]:
                    st.markdown("✅ **Matched:** " + ", ".join(j["matched"][:15]))
                if j["missing"]:
                    st.markdown("❌ **Missing:** " + ", ".join(j["missing"]))
                st.write(j["description"][:700] + ("..." if len(j["description"]) > 700 else ""))
                b1, b2, b3, b4 = st.columns(4)
                b1.link_button("Open posting ↗", j["url"])
                if b2.button("💾 Save", key=f"s{i}{j['url'][-12:]}"):
                    st.session_state.tracker[j["url"]] = {"job": j, "status": "Saved"}
                    db.save_tracker_item(j["url"], j, "Saved")
                    st.toast("Saved")
                if b3.button("✅ Applied", key=f"a{i}{j['url'][-12:]}"):
                    st.session_state.tracker[j["url"]] = {"job": j, "status": "Applied"}
                    db.save_tracker_item(j["url"], j, "Applied")
                    st.toast("Marked as applied")
                if b4.button("🙈 Hide", key=f"h{i}{j['url'][-12:]}"):
                    st.session_state.hidden.add(j["url"])
                    st.rerun()

        df = pd.DataFrame([{k: j[k] for k in ["score", "title", "company", "location", "remote",
                                               "salary", "source", "posted", "url"]} for j in shown])
        st.download_button("⬇️ Download results (CSV)", df.to_csv(index=False), "jobs.csv", "text/csv")

# --------------------------------------------------------------------------
# Tab 4: Tracker
# --------------------------------------------------------------------------
with tab_tracker:
    tr = st.session_state.tracker
    if not tr:
        st.info("Saved and applied jobs will appear here.")
    else:
        for url, item in list(tr.items()):
            j = item["job"]
            c1, c2, c3 = st.columns([5, 2, 1])
            c1.markdown(f"**[{j['title']}]({url})** — {j['company']}  \n{j['location']} · {j['source']}")
            new_status = c2.selectbox("Status", STATUSES, index=STATUSES.index(item["status"]),
                                      key=f"st{url[-20:]}", label_visibility="collapsed")
            if new_status != item["status"]:
                item["status"] = new_status
                db.save_tracker_item(url, j, new_status)
            if c3.button("Remove", key=f"rm{url[-20:]}"):
                del tr[url]
                db.delete_tracker_item(url)
                st.rerun()
        out = pd.DataFrame([{"status": v["status"], "title": v["job"]["title"],
                             "company": v["job"]["company"], "url": u} for u, v in tr.items()])
        st.download_button("⬇️ Export tracker (CSV)", out.to_csv(index=False), "tracker.csv", "text/csv")

# --------------------------------------------------------------------------
# Tab 5: AI tools
# --------------------------------------------------------------------------
with tab_ai:
    p = st.session_state.profile
    jobs = st.session_state.jobs
    if not p or not jobs:
        st.info("Run a search first, then pick a job here.")
    else:
        idx = st.selectbox("Choose a job", range(min(len(jobs), 50)),
                           format_func=lambda i: f"{jobs[i]['score']}% · {jobs[i]['title']} · {jobs[i]['company']}")
        job = jobs[idx]
        tone = st.selectbox("Cover letter tone", ["Professional", "Enthusiastic", "Concise"])
        c1, c2 = st.columns(2)

        if c1.button("✍️ Cover letter"):
            with st.spinner("Writing..."):
                try:
                    st.markdown(llm([
                        {"role": "system", "content": "You write tailored, honest cover letters. "
                         "Never invent experience that is not in the resume. Max 250 words."},
                        {"role": "user", "content": f"Tone: {tone}\n\nRESUME:\n{st.session_state.resume_text[:6000]}"
                         f"\n\nJOB: {job['title']} at {job['company']}\n{job['description'][:3000]}"}],
                        temperature=0.6, max_tokens=700))
                except Exception as e:
                    st.error(e)

        if c2.button("🔎 ATS keyword gap + resume tips"):
            with st.spinner("Analyzing..."):
                try:
                    st.markdown(llm([
                        {"role": "system", "content": "You are an ATS and resume expert. Give: 1) keywords in the "
                         "job missing from the resume, 2) keywords already matched, 3) five specific, honest "
                         "resume improvements for this job. Use short bullet points."},
                        {"role": "user", "content": f"RESUME:\n{st.session_state.resume_text[:6000]}"
                         f"\n\nJOB: {job['title']} at {job['company']}\n{job['description'][:3000]}"}],
                        temperature=0.3, max_tokens=900))
                except Exception as e:
                    st.error(e)

# --------------------------------------------------------------------------
# Tab 6: Alerts (email / Telegram)
# --------------------------------------------------------------------------
with tab_alerts:
    p = st.session_state.profile
    cfg = db.load_alert_config()
    if not p:
        st.info("Analyze your resume first - alerts reuse your saved profile.")
    else:
        st.caption("Settings are saved here; the alert script (`alerts.py`) does the sending. "
                   "Secrets such as the SMTP password and bot token are read from environment "
                   "variables (see `.env.example`), never stored in the database.")
        st.markdown(" · ".join(f"{'✅' if ok else '❌'} {name}" for name, ok in alerts.env_status().items()))

        default_titles = ", ".join(p.get("suggested_search_titles") or p.get("job_titles", [])[:3])
        countries = list(COUNTRIES)
        modes = ["Any", "Remote only", "On-site only"]
        look_back = [1, 3, 7, 14]
        intervals = [6, 12, 24, 48, 168]

        with st.form("alert_form"):
            titles = st.text_input("Job titles to watch (comma separated)", cfg.get("titles", default_titles))
            c1, c2, c3 = st.columns(3)
            location = c1.text_input("Location", cfg.get("location", p.get("location", "")))
            country_name = c2.selectbox("Country", countries,
                                        index=countries.index(cfg.get("country_name", "Pakistan")))
            remote = c3.selectbox("Work mode", modes, index=modes.index(cfg.get("remote", "Any")))
            c4, c5, c6 = st.columns(3)
            days = c4.selectbox("Look back (days)", look_back, index=look_back.index(cfg.get("days", 3)))
            min_score = c5.slider("Minimum match score", 0, 100, cfg.get("min_score", 40))
            max_jobs = c6.slider("Max jobs per alert", 1, 25, cfg.get("max_jobs", 10))
            sources = st.multiselect("Sources", list(CONNECTORS),
                                     default=[x for x in cfg.get("sources", list(CONNECTORS)) if x in CONNECTORS])
            interval = st.selectbox("Check every (daemon mode)", intervals,
                                    index=intervals.index(cfg.get("interval_hours", 24)),
                                    format_func=lambda h: f"{h} hours" if h < 168 else "week")
            e1, e2 = st.columns(2)
            email_to = e1.text_input("Send email to", cfg.get("email_to", ""))
            tg_chat = e2.text_input("Telegram chat id", cfg.get("telegram_chat_id", ""),
                                    help="Message @userinfobot on Telegram to get your id, then press Start on your own bot.")
            if st.form_submit_button("💾 Save alert settings", type="primary"):
                cfg = {"titles": titles, "location": location, "country_name": country_name,
                       "remote": remote, "days": days, "min_score": min_score, "max_jobs": max_jobs,
                       "sources": sources, "interval_hours": interval,
                       "email_to": email_to.strip(), "telegram_chat_id": tg_chat.strip()}
                db.save_alert_config(cfg)
                st.success("Alert settings saved.")

        b1, b2 = st.columns(2)
        if b1.button("📨 Send test message"):
            ok, errs = alerts.send_all(db.load_alert_config(), "ResumeJobMatch test",
                                       "Your job alerts are working.")
            if ok:
                st.success("Test sent via: " + ", ".join(ok))
            for e in errs:
                st.error(e)
        if b2.button("▶️ Run alert now"):
            with st.spinner("Searching and sending..."):
                res = alerts.run_once(api_keys())
            if "error" in res:
                st.error(res["error"])
            else:
                st.success(f"Checked {res['searched']} jobs, {res['new']} new match(es), "
                           f"sent via: {', '.join(res['sent_via']) or 'nobody'}")
                for e in res["errors"]:
                    st.warning(e)

        st.markdown("**Run it automatically** (keep a machine on, since Streamlit Cloud sleeps):")
        st.code("python alerts.py --daemon            # loop every N hours\n"
                "0 8 * * * cd /path/to/app && python alerts.py   # or: cron, daily 8am", language="bash")
