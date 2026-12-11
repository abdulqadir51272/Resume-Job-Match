"""
core.py - UI-independent logic shared by app.py (Streamlit) and alerts.py.

Job connectors use official APIs / public feeds only. Scraping LinkedIn,
Facebook or Instagram violates their Terms of Service and is not implemented.
"""

import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher

import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HTTP_TIMEOUT = 20
HEADERS = {"User-Agent": "ResumeJobMatch/1.0 (personal job search tool)"}

ADZUNA_COUNTRIES = {"at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
                    "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za"}
COUNTRIES = {"Pakistan": "pk", "United States": "us", "United Kingdom": "gb",
             "UAE": "ae", "Saudi Arabia": "sa", "Canada": "ca", "Australia": "au",
             "India": "in", "Germany": "de", "Singapore": "sg"}


def keys_from_env() -> dict:
    """API keys for the job sources, read from environment variables."""
    return {
        "rapid": os.getenv("RAPIDAPI_KEY", ""),
        "adzuna_id": os.getenv("ADZUNA_APP_ID", ""),
        "adzuna_key": os.getenv("ADZUNA_APP_KEY", ""),
    }


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def clean_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def make_job(**kw) -> dict:
    base = dict(title="", company="", location="", remote=False, salary="",
                description="", posted="", source="", url="")
    base.update(kw)
    base["description"] = clean_html(base["description"])[:6000]
    return base


def fmt_salary(lo, hi, cur="") -> str:
    if lo and hi:
        return f"{cur} {int(lo):,} - {int(hi):,}".strip()
    if lo or hi:
        return f"{cur} {int(lo or hi):,}".strip()
    return ""


def parse_date(s: str):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return None


# --------------------------------------------------------------------------
# Connectors: fn(query, location, filters, keys) -> list[job dict]
# --------------------------------------------------------------------------
def fetch_jsearch(query, loc, f, keys) -> list[dict]:
    """JSearch (RapidAPI) aggregates Google for Jobs: LinkedIn, Indeed, Glassdoor, etc."""
    key = keys.get("rapid")
    if not key:
        raise RuntimeError("JSearch skipped (no RapidAPI key)")
    params = {"query": f"{query} in {loc}" if loc else query, "page": "1",
              "num_pages": "1", "country": f["country"]}
    days = f["days"]
    params["date_posted"] = "today" if days <= 1 else "3days" if days <= 3 else "week" if days <= 7 else "month"
    if f["remote"] == "Remote only":
        params["remote_jobs_only"] = "true"
    r = requests.get("https://jsearch.p.rapidapi.com/search", params=params, timeout=HTTP_TIMEOUT,
                     headers={"X-RapidAPI-Key": key, "X-RapidAPI-Host": "jsearch.p.rapidapi.com"})
    r.raise_for_status()
    out = []
    for j in r.json().get("data", []):
        out.append(make_job(
            title=j.get("job_title", ""), company=j.get("employer_name", ""),
            location=", ".join(x for x in [j.get("job_city"), j.get("job_state"), j.get("job_country")] if x),
            remote=bool(j.get("job_is_remote")),
            salary=fmt_salary(j.get("job_min_salary"), j.get("job_max_salary"), j.get("job_salary_currency") or ""),
            description=j.get("job_description", ""), posted=j.get("job_posted_at_datetime_utc") or "",
            source=f"JSearch / {j.get('job_publisher') or 'Google Jobs'}", url=j.get("job_apply_link", "")))
    return out


def fetch_adzuna(query, loc, f, keys) -> list[dict]:
    app_id, app_key = keys.get("adzuna_id"), keys.get("adzuna_key")
    if not (app_id and app_key):
        raise RuntimeError("Adzuna skipped (no app id/key)")
    if f["country"] not in ADZUNA_COUNTRIES:
        raise RuntimeError(f"Adzuna does not cover '{f['country']}'")
    params = {"app_id": app_id, "app_key": app_key, "what": query, "results_per_page": 30,
              "max_days_old": f["days"], "content-type": "application/json"}
    if loc:
        params["where"] = loc
    r = requests.get(f"https://api.adzuna.com/v1/api/jobs/{f['country']}/search/1",
                     params=params, timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    return [make_job(
        title=j.get("title", ""), company=(j.get("company") or {}).get("display_name", ""),
        location=(j.get("location") or {}).get("display_name", ""),
        salary=fmt_salary(j.get("salary_min"), j.get("salary_max")),
        description=j.get("description", ""), posted=j.get("created", ""),
        source="Adzuna", url=j.get("redirect_url", "")) for j in r.json().get("results", [])]


def fetch_remotive(query, loc, f, keys) -> list[dict]:
    r = requests.get("https://remotive.com/api/remote-jobs", params={"search": query, "limit": 40},
                     headers=HEADERS, timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    return [make_job(
        title=j.get("title", ""), company=j.get("company_name", ""),
        location=j.get("candidate_required_location", "Worldwide"), remote=True,
        salary=j.get("salary", ""), description=j.get("description", ""),
        posted=j.get("publication_date", ""), source="Remotive", url=j.get("url", ""))
        for j in r.json().get("jobs", [])]


def fetch_arbeitnow(query, loc, f, keys) -> list[dict]:
    r = requests.get("https://www.arbeitnow.com/api/job-board-api", headers=HEADERS, timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
    out = []
    for j in r.json().get("data", []):
        blob = f"{j.get('title', '')} {' '.join(j.get('tags', []))}".lower()
        if words and not any(w in blob for w in words):
            continue
        posted = ""
        if j.get("created_at"):
            posted = datetime.fromtimestamp(j["created_at"], tz=timezone.utc).isoformat()
        out.append(make_job(
            title=j.get("title", ""), company=j.get("company_name", ""), location=j.get("location", ""),
            remote=bool(j.get("remote")), description=j.get("description", ""),
            posted=posted, source="Arbeitnow", url=j.get("url", "")))
    return out


CONNECTORS = {
    "JSearch (LinkedIn/Indeed/Glassdoor via Google Jobs)": fetch_jsearch,
    "Adzuna": fetch_adzuna,
    "Remotive (remote jobs)": fetch_remotive,
    "Arbeitnow": fetch_arbeitnow,
}


# --------------------------------------------------------------------------
# Search + de-duplication
# --------------------------------------------------------------------------
def dedupe(jobs: list[dict]) -> list[dict]:
    kept, keys = [], []
    for j in jobs:
        key = re.sub(r"\W+", " ", f"{j['title']} {j['company']}".lower()).strip()
        if not j["url"] or not key:
            continue
        if any(SequenceMatcher(None, key, k).ratio() > 0.92 for k in keys):
            continue
        keys.append(key)
        kept.append(j)
    return kept


def search_jobs(titles, location, filters, sources, keys=None):
    """Query all selected sources in parallel. Returns (jobs, error_messages)."""
    keys = keys or keys_from_env()
    tasks, jobs, errors = [], [], []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for src in sources:
            for t in titles[:3]:
                tasks.append((src, ex.submit(CONNECTORS[src], t, location, filters, keys)))
        for src, fut in tasks:
            try:
                jobs.extend(fut.result())
            except Exception as e:
                msg = f"{src.split(' (')[0]}: {e}"
                if msg not in errors:
                    errors.append(msg)

    cutoff = datetime.now(timezone.utc) - timedelta(days=filters["days"])
    jobs = [j for j in jobs if not (parse_date(j["posted"]) and parse_date(j["posted"]) < cutoff)]
    if filters["remote"] == "Remote only":
        jobs = [j for j in jobs if j["remote"]]
    elif filters["remote"] == "On-site only":
        jobs = [j for j in jobs if not j["remote"]]
    return dedupe(jobs), errors


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def skill_in_text(skill: str, text: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(skill.lower()) + r"(?!\w)", text))


def score_jobs(jobs: list[dict], profile: dict, resume_text: str) -> list[dict]:
    """Score 0-100 = 45% TF-IDF similarity + 40% skill coverage + 15% title similarity."""
    if not jobs:
        return jobs
    skills = [s for s in profile.get("skills", []) if s.strip()]
    titles = profile.get("suggested_search_titles", []) + profile.get("job_titles", [])
    profile_doc = " ".join([profile.get("summary", ""), " ".join(skills),
                            " ".join(titles), resume_text[:3000]])
    docs = [profile_doc] + [f"{j['title']} {j['title']} {j['description']}" for j in jobs]
    try:
        tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1).fit_transform(docs)
        sims = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()
    except ValueError:
        sims = [0.0] * len(jobs)

    for j, sim in zip(jobs, sims):
        text = f"{j['title']} {j['description']}".lower()
        matched = [s for s in skills if skill_in_text(s, text)]
        denom = max(1, min(len(skills), 12))
        skill_cov = min(1.0, len(matched) / denom)
        title_sim = max([SequenceMatcher(None, j["title"].lower(), t.lower()).ratio() for t in titles] or [0])
        semantic = min(1.0, float(sim) * 3.0)
        j["score"] = round(100 * (0.45 * semantic + 0.40 * skill_cov + 0.15 * title_sim))
        j["matched"] = matched
        j["missing"] = []
        j["reason"] = ""
    return sorted(jobs, key=lambda x: x["score"], reverse=True)
