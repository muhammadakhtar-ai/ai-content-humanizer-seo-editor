"""AI Content Humanizer + SEO Editor — Streamlit UI (Phase 2, Advanced v2, Design v4).

Run:  streamlit run app.py
Key:  GEMINI_API_KEY from .env / st.secrets, or the sidebar field.

v2 Advanced: content-type presets, brand-voice matching, long-document
chunking (up to 12,000 words), auto-fix loop for banned words, advanced
human-likeness indicators, Track Changes .docx, Editor QA Report and a
one-click client Delivery ZIP.
"""
from __future__ import annotations

import difflib
import io
import os

import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from analyzer import (
    audit_banned,
    count_keyword,
    get_advanced_metrics,
    get_metrics,
    keyword_in_first_100_words,
    similarity_percent,
)
from exporter import (
    build_delivery_zip,
    build_docx_bytes,
    build_report_markdown,
    build_tracked_changes_docx_bytes,
    to_markdown_bytes,
    to_text_bytes,
)
from llm_service import AVAILABLE_MODELS, DEFAULT_MODEL, HumanizerError, humanize
from schemas import MAX_WORDS, HumanizeRequest

load_dotenv()

st.set_page_config(page_title="AI Content Humanizer + SEO Editor", page_icon="✎", layout="wide")

# ---------------------------------------------------------------------------
# Design system (v5) — supplied contrast fixes + scoped SaaS layer.
# Grid: 4/8px spacing scale. Surfaces: neutral foundation, hairline borders,
# one brand accent (#635BFF), semantic colors only for status.
# Type: display 28/-0.02em, section 18, body 15/1.55, metadata 11 uppercase.
# All numerals use tabular-nums so metrics never shift width.
# ---------------------------------------------------------------------------
DESIGN_CSS = """
<style>
:root{
  --db-blue:#1668E8; --db-blue-dark:#0B4FBA; --db-navy:#0A2A6B;
  --db-ink:#12263F; --db-muted:#5B7292; --db-line:#D7E4F6;
  --db-bg:#EDF3FC; --db-card:#FFFFFF;
}
html,body,[data-testid="stAppViewContainer"]{ background:var(--db-bg); }
[data-testid="stAppViewContainer"]{ background:linear-gradient(180deg,#F2F7FE 0%, var(--db-bg) 260px); }
.block-container{ padding-top:2.2rem!important; max-width:1180px; }
[data-testid="stSidebar"]{ background:#FFFFFF; border-right:1px solid var(--db-line); }
[data-testid="stSidebar"] *{ color:var(--db-ink); }
h1,h2,h3{ color:var(--db-navy); letter-spacing:-0.02em; }
p,li,label{ font-variant-numeric:tabular-nums; }

/* Brand block */
.db-brand{ display:flex; gap:10px; align-items:flex-start; margin:2px 0 14px; }
.db-brand .db-feather{ flex:0 0 auto; width:40px; height:40px; border-radius:10px;
  background:linear-gradient(135deg,#2B7FFF,#1668E8); display:flex; align-items:center; justify-content:center; }
.db-brand .db-name{ font-size:19px; font-weight:800; line-height:1.12; color:var(--db-navy); }
.db-brand .db-tag{ font-size:11.5px; color:var(--db-muted); margin-top:3px; letter-spacing:.02em; }

/* Sidebar nav (radio styled as a menu) */
[data-testid="stSidebar"] div[role="radiogroup"]{ gap:2px; }
[data-testid="stSidebar"] div[role="radiogroup"] label{
  display:flex!important; width:100%; padding:9px 12px; border-radius:9px;
  border-left:3px solid transparent; cursor:pointer; margin:0!important; }
[data-testid="stSidebar"] div[role="radiogroup"] label:hover{ background:#F0F6FF; }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked){
  background:#E7F0FE; border-left:3px solid var(--db-blue); }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p{ color:var(--db-blue); font-weight:700; }
[data-testid="stSidebar"] div[role="radiogroup"] label input{ display:none; }
[data-testid="stSidebar"] div[role="radiogroup"] label p{ font-size:14.5px; margin:0; }

/* Plan card + version */
.db-plan{ background:#F4F9FF; border:1px solid var(--db-line); border-radius:12px; padding:12px 14px; margin-top:14px; }
.db-plan .db-plan-label{ font-size:11px; text-transform:uppercase; letter-spacing:.08em; color:var(--db-muted); }
.db-plan .db-plan-name{ font-size:16px; font-weight:800; color:var(--db-navy); margin:2px 0; }
.db-version{ font-size:11.5px; color:var(--db-muted); margin-top:14px; line-height:1.5; }

/* Hero */
.db-hero{ position:relative; overflow:hidden; border-radius:18px; padding:30px 34px 30px;
  background:
    radial-gradient(560px 240px at 88% -10%, rgba(255,255,255,.75), rgba(255,255,255,0) 60%),
    radial-gradient(700px 300px at 105% 115%, rgba(22,104,232,.35), rgba(22,104,232,0) 60%),
    linear-gradient(115deg,#DCEBFF 0%, #A9CCFF 48%, #6FA8FF 100%);
  border:1px solid #B9D4FA; margin-bottom:18px; }
.db-hero .db-pill{ display:inline-block; background:rgba(255,255,255,.65); color:var(--db-blue-dark);
  border:1px solid rgba(255,255,255,.9); font-size:12px; font-weight:700; padding:4px 12px; border-radius:999px; }
.db-hero h1{ font-size:42px; line-height:1.08; margin:14px 0 10px; max-width:560px; color:var(--db-navy); }
.db-hero p{ font-size:16.5px; color:#1D3A63; margin:0; max-width:520px; }
.db-hero .db-doc{ position:absolute; right:38px; top:26px; width:150px; opacity:.95; }

/* Cards + inputs */
[data-testid="stVerticalBlockBorderWrapper"]{ background:var(--db-card); border:1px solid var(--db-line)!important;
  border-radius:16px!important; box-shadow:0 6px 22px rgba(16,60,130,.06); }
.db-cardhead{ display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; }
.db-cardhead .db-cardtitle{ font-size:17px; font-weight:800; color:var(--db-navy); }
.db-count{ background:#EAF2FE; color:var(--db-blue-dark); font-size:12.5px; font-weight:700;
  padding:4px 12px; border-radius:999px; font-variant-numeric:tabular-nums; }
textarea, input[type="text"]{ border-radius:10px!important; }
[data-testid="stFileUploader"] section{ border:1.6px dashed #9CC0F5!important; background:#F4F9FF!important; border-radius:12px!important; }

/* Buttons */
.stButton button, .stDownloadButton button{ border-radius:10px; font-weight:600; }
button[kind="primary"]{ background:linear-gradient(180deg,#2B7FFF,#1668E8)!important; border:none!important;
  color:#FFFFFF!important; min-height:54px; font-size:16.5px; border-radius:12px!important;
  box-shadow:0 10px 22px rgba(22,104,232,.28); }
button[kind="primary"] *{ color:#FFFFFF!important; }
button[kind="primary"]:hover{ background:linear-gradient(180deg,#3B86FF,#0B5ED7)!important; }
button[kind="secondary"]{ background:#FFFFFF!important; border:1px solid var(--db-line)!important; color:var(--db-ink)!important; }
button[kind="secondary"] *{ color:var(--db-ink)!important; }
button:focus-visible, a:focus-visible, input:focus-visible, textarea:focus-visible{
  outline:2px solid var(--db-blue)!important; outline-offset:1px; }

/* Slider */
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]{ background:var(--db-blue); }
[data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"]{ color:var(--db-muted); }

/* Progress + tabs */
[data-testid="stProgress"] > div > div > div{ background:var(--db-blue); }
button[data-baseweb="tab"]{ font-weight:600; }
button[data-baseweb="tab"][aria-selected="true"]{ color:var(--db-blue); }
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{ background:var(--db-blue); }

/* Feature strip */
.db-feats{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:0; background:#fff; border:1px solid var(--db-line);
  border-radius:14px; padding:16px 8px; margin-top:16px; box-shadow:0 6px 22px rgba(16,60,130,.05); }
.db-feat{ display:flex; gap:12px; align-items:center; padding:2px 18px; }
.db-feat + .db-feat{ border-left:1px solid var(--db-line); }
.db-feat .db-ic{ flex:0 0 auto; width:38px; height:38px; border-radius:50%; background:#E7F6F0;
  display:flex; align-items:center; justify-content:center; color:#0E9F6E; font-weight:800; }
.db-feat .db-ft{ font-weight:800; color:var(--db-navy); font-size:14.5px; }
.db-feat .db-fs{ color:var(--db-muted); font-size:12.5px; }
.hz-empty{ background:#fff; border:1px solid var(--db-line); border-radius:14px; padding:18px 20px; margin-top:14px; }
.hz-empty h3{ margin:0 0 8px; color:var(--db-navy); }
.hz-before{ color:#B3261E; font-weight:700; } .hz-after{ color:#0E7A4F; font-weight:700; }
.hz-row{ display:flex; justify-content:space-between; gap:16px; padding:9px 2px; border-bottom:1px solid var(--db-line); }
.hz-row .k{ color:var(--db-ink); font-weight:600; } .hz-row .k small{ display:block; color:var(--db-muted); font-weight:400; }
.hz-row .v{ font-weight:800; color:var(--db-navy); font-variant-numeric:tabular-nums; }
@media (max-width: 820px){ .db-hero .db-doc{ display:none; } .db-hero h1{ font-size:32px; }
  .db-feats{ grid-template-columns:1fr; gap:12px; } .db-feat + .db-feat{ border-left:none; } }
</style>
"""
st.markdown(DESIGN_CSS, unsafe_allow_html=True)


CLIENT_DELIVERY_NOTE = (
    "Hi! Here is your finalized content. It has been edited for natural human tone, "
    "grammar, readability, and natural SEO keyword placement. "
    "Let me know if you'd like any minor adjustments!"
)

CONTENT_TYPES = [
    "General", "Blog Article", "LinkedIn Post", "Product Description",
    "Website Copy", "Email / Newsletter", "Cover Letter", "Portfolio / CV",
]

SAMPLE_TEXT = """In today's fast-paced world, businesses utilize numerous tools to leverage social media. Furthermore, it is important to note that consistent posting can revolutionize your brand and unlock new growth. Moreover, a seamless strategy will foster trust and elevate your presence in the digital landscape."""


def _secret_key() -> str:
    try:
        value = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        value = ""
    return str(value or os.getenv("GEMINI_API_KEY", "") or "")


def _read_upload(uploaded) -> str:
    """Extract text from an uploaded .txt or .docx file."""
    name = (uploaded.name or "").lower()
    if name.endswith(".txt"):
        return uploaded.getvalue().decode("utf-8", errors="replace")
    if name.endswith(".docx"):
        from docx import Document  # local import: only needed for uploads

        doc = Document(io.BytesIO(uploaded.getvalue()))
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return ""



# ---------------------------------------------------------------- sidebar
from datetime import datetime

_FEATHER_SVG = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none">'
    '<path d="M20.2 3.8c-5.5-.6-11 1.9-13.9 6.6-1.6 2.6-2.3 6.1-2.4 9.4 3.3-.1 6.8-.8 9.4-2.4 4.7-2.9 7.2-8.4 6.6-13.9" '
    'stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round"/>'
    '<path d="M4 20L14.5 9.5" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round"/></svg>'
)

with st.sidebar:
    # Key loads silently: no status line anywhere on the page (his order).
    env_key = _secret_key()
    if env_key:
        api_key = env_key
    else:
        st.warning("No API key in .env / secrets")
        # Fallback only: never stored, never logged, lives in this session only.
        api_key = st.text_input("Paste Gemini API key (session only)", type="password")

    st.markdown(
        f"""
        <div class="db-brand">
          <div class="db-feather">{_FEATHER_SVG}</div>
          <div>
            <div class="db-name">AI Content<br>Humanizer</div>
            <div class="db-tag">Humanize &middot; Refine &middot; Publish</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    view = st.radio(
        "Menu",
        ["Dashboard", "Humanize Content", "Content History", "Quality Assurance", "Downloads", "Settings"],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown('<div class="db-plan">', unsafe_allow_html=True)
    st.markdown('<div class="db-plan-label">Your Plan</div>', unsafe_allow_html=True)
    package_tier = st.selectbox(
        "Your Plan",
        ["Basic", "Standard", "Premium"],
        index=0,
        label_visibility="collapsed",
    )
    st.markdown(
        f'<div class="db-plan-name">{package_tier} Package</div>'
        f'<div style="font-size:12.5px;color:var(--db-muted)">12,000 words max per job</div>',
        unsafe_allow_html=True,
    )
    st.progress(1.0 if package_tier == "Premium" else 0.66 if package_tier == "Standard" else 0.33)
    st.markdown("</div>", unsafe_allow_html=True)

    model = st.selectbox("Gemini Model", AVAILABLE_MODELS, index=0)
    st.markdown(
        '<div class="db-version">AI Content Humanizer v1.0.0<br>Smart Writing. Naturally Human.</div>',
        unsafe_allow_html=True,
    )


def _report_for(result, request):
    """Recompute the QA report + metrics for a finished job (QA/Downloads views)."""
    before = get_metrics(request.raw_text)
    after = get_metrics(result.edited_content)
    adv_before = get_advanced_metrics(request.raw_text)
    adv_after = get_advanced_metrics(result.edited_content)
    audit = audit_banned(result.edited_content)
    report_md = build_report_markdown(
        topic=request.topic, package_tier=request.package_tier, content_type=request.content_type,
        before_words=before.word_count, after_words=after.word_count,
        before_grade=before.flesch_kincaid_grade, after_grade=after.flesch_kincaid_grade,
        before_ease=before.flesch_reading_ease, after_ease=after.flesch_reading_ease,
        sentence_variety_before=adv_before.sentence_variety, sentence_variety_after=adv_after.sentence_variety,
        keyword=request.main_keyword, keyword_count=count_keyword(result.edited_content, request.main_keyword),
        banned_passed=audit.passed, banned_hits=audit.hits,
        similarity=similarity_percent(request.raw_text, result.edited_content),
        meta_title=result.meta_title, meta_description=result.meta_description,
    )
    return report_md, audit


# ---------------------------------------------------------------- views
if view == "Content History":
    st.header("Content History")
    history = st.session_state.get("history", [])
    if not history:
        st.info("No jobs yet in this session. Run your first job from the Dashboard and it will appear here.")
    else:
        for item in reversed(history):
            st.markdown(
                f"**{item['time']}** &middot; {item['words']:,} words &middot; {item['package']} &middot; "
                f"{item['content_type']} &middot; {item['model']}" + (" &middot; Deep" if item["deep"] else ""),
                unsafe_allow_html=True,
            )
            st.divider()
    st.stop()

if view == "Quality Assurance":
    st.header("Quality Assurance")
    _res = st.session_state.get("result")
    _req = st.session_state.get("request")
    if _res is None or _req is None:
        st.info("No finished job yet. Quality results for your latest job will appear here.")
    else:
        _report, _audit = _report_for(_res, _req)
        if _audit.passed:
            st.success("Banned-Word Regex Audit: PASS. 0 banned words or phrases found.")
        else:
            st.error(f"Banned-Word Regex Audit: FAIL. {_audit.total} hit(s): "
                     + ", ".join(f"{k} x{v}" for k, v in sorted(_audit.hits.items())))
        st.markdown(_report)
    st.stop()

if view == "Downloads":
    st.header("Downloads")
    _res = st.session_state.get("result")
    _req = st.session_state.get("request")
    if _res is None or _req is None:
        st.info("No finished job yet. Your delivery files will appear here after a job completes.")
    else:
        _report, _audit = _report_for(_res, _req)
        _edited = _res.edited_content
        _tracked = build_tracked_changes_docx_bytes(_req.raw_text, _edited)
        _zip = build_delivery_zip(
            edited_markdown=_edited, original_text=_req.raw_text,
            topic=_req.topic, report_markdown=_report,
        )
        d1, d2 = st.columns(2)
        d1.download_button("Clean .docx (Word)", build_docx_bytes(_edited, title=_req.topic),
                           "humanized-content.docx",
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        d2.download_button("Track Changes .docx (Word)", _tracked, "humanized-tracked-changes.docx",
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        d3, d4 = st.columns(2)
        d3.download_button("Full Delivery ZIP", _zip, "client-delivery-package.zip", "application/zip")
        d4.download_button("Editor QA Report (.md)", to_markdown_bytes(_report),
                           "editor-qa-report.md", "text/markdown")
    st.stop()

if view == "Settings":
    st.header("Settings")
    st.write(f"**Gemini model in use:** {model}")
    st.write("**API key:** loaded from `.env` / Streamlit secrets when available. "
             "A key pasted in the sidebar is used for this session only and is never stored or logged.")
    st.write(f"**Current plan:** {package_tier} Package, up to {MAX_WORDS:,} words per job.")
    st.write("**Version:** AI Content Humanizer v1.0.0")
    st.stop()

# ---------------------------------------------------------------- hero
_DOC_SVG = (
    '<svg class="db-doc" viewBox="0 0 160 170" fill="none">'
    '<rect x="18" y="8" width="112" height="148" rx="12" fill="#FFFFFF" opacity="0.95"/>'
    '<path d="M104 8l26 26h-26z" fill="#B9D4FA"/>'
    '<rect x="36" y="52" width="76" height="9" rx="4.5" fill="#1668E8"/>'
    '<rect x="36" y="72" width="88" height="7" rx="3.5" fill="#C7DBFA"/>'
    '<rect x="36" y="88" width="88" height="7" rx="3.5" fill="#C7DBFA"/>'
    '<rect x="36" y="104" width="60" height="7" rx="3.5" fill="#C7DBFA"/>'
    '<circle cx="118" cy="132" r="22" fill="#1668E8"/>'
    '<path d="M107 132l8 8 15-16" stroke="#FFFFFF" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)
st.markdown(
    f"""
    <div class="db-hero">
      {_DOC_SVG}
      <span class="db-pill">AI Writing Enhancement Platform</span>
      <h1>Make AI Writing<br>Sound Natural.</h1>
      <p>Transform AI-generated drafts into polished, human-like content.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- workspace
if "raw_text" not in st.session_state:
    st.session_state.raw_text = ""
_current_words = len(st.session_state.raw_text.split()) if st.session_state.raw_text.strip() else 0

with st.container(border=True):
    st.markdown(
        f"""
        <div class="db-cardhead">
          <span class="db-cardtitle">Your Content</span>
          <span class="db-count">{_current_words:,} / {MAX_WORDS:,} words</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    up_col, paste_col = st.columns(2)
    with up_col:
        uploaded = st.file_uploader(
            "Upload a File (TXT, DOCX)", type=["txt", "docx"],
            help="Or drag and drop your file into the box.",
        )
        if uploaded is not None:
            try:
                st.session_state.raw_text = _read_upload(uploaded)
                st.info(f"Loaded **{uploaded.name}**: {len(st.session_state.raw_text.split()):,} words.")
            except Exception:
                st.error("That file could not be read. Try a plain .txt file instead.")
        if st.button("Load sample text (test)", use_container_width=True):
            st.session_state.raw_text = SAMPLE_TEXT
    with paste_col:
        raw_text = st.text_area(
            "Or paste your content here...",
            key="raw_text",
            height=196,
            placeholder="Or paste your content here...",
        )
    word_count = len(raw_text.split()) if raw_text.strip() else 0

    with st.expander("SEO details (topic, keyword, audience, brand voice)"):
        s1, s2 = st.columns(2)
        with s1:
            topic = st.text_input("Topic", placeholder="e.g. Social media tips for small shops")
            main_keyword = st.text_input("Main Keyword", placeholder="e.g. social media marketing (None for Basic)")
        with s2:
            target_audience = st.text_input("Target Audience", value="General", placeholder="General / B2B / Beginners")
            brand_voice = st.text_area("Brand voice sample (optional)", height=80,
                                       placeholder="Paste 2-3 sentences of the client's own writing to match its voice.")
            secondary_keywords = st.text_input("Secondary Keywords (optional)", placeholder="e.g. content editing, ai writing tools")

    st.markdown("#### Writing Preferences")
    p1, p2, p3 = st.columns(3)
    with p1:
        content_type = st.selectbox("Content Type", CONTENT_TYPES, index=0)
    with p2:
        tone = st.selectbox("Writing Tone", ["Professional", "Friendly", "Conversational Blog"], index=0)
    with p3:
        strength_value = st.slider(
            "Humanization Strength", min_value=10, max_value=100, value=70, format="%d%%",
            help="50% or more adds the Deep second rewrite pass: slower, stronger humanizing.",
        )
        deep_mode = strength_value >= 50
        st.caption(f"Deep second pass: **{'ON' if deep_mode else 'OFF'}** ({strength_value}%)")

    run = st.button("Humanize My Content →", type="primary", use_container_width=True)

    if run:
        if not api_key:
            st.error("Add your Gemini API key first (sidebar, .env, or Streamlit secrets).")
        elif not raw_text.strip():
            st.error("Raw text is empty. Paste text or upload a file first.")
        elif word_count > MAX_WORDS:
            st.error(f"Text is {word_count:,} words. Split it. The limit is {MAX_WORDS:,} words per job.")
        else:
            try:
                request = HumanizeRequest(
                    package_tier=package_tier, topic=topic, main_keyword=main_keyword,
                    target_tone=tone, target_audience=target_audience or "General",
                    content_type=content_type, brand_voice_sample=brand_voice or "",
                    secondary_keywords=secondary_keywords or "", strength_percent=strength_value,
                    raw_text=raw_text,
                )
            except ValidationError as exc:
                st.error(str(exc.errors()[0].get("msg", "Invalid input.")))
            else:
                progress = st.progress(0.0, text="Editing...")
                status_line = st.empty()

                def _on_progress(done: int, total: int) -> None:
                    progress.progress(done / total, text=f"Editing part {done} of {total}...")

                def _on_status(message: str) -> None:
                    status_line.info(message)

                try:
                    result = humanize(request, api_key=api_key, model=model,
                                      on_progress=_on_progress, deep=deep_mode, on_status=_on_status)
                except HumanizerError as exc:
                    progress.empty()
                    status_line.empty()
                    st.error(str(exc))
                else:
                    progress.empty()
                    status_line.empty()
                    st.session_state.result = result
                    st.session_state.request = request
                    st.session_state.setdefault("history", []).append({
                        "time": datetime.now().strftime("%H:%M"),
                        "words": word_count, "package": package_tier,
                        "content_type": content_type, "model": model, "deep": deep_mode,
                    })
                    st.success("Done. Your edited content, metrics, changes and delivery package are in the tabs below.")

st.markdown(
    """
    <div class="db-feats">
      <div class="db-feat"><div class="db-ic">&#10003;</div><div>
        <div class="db-ft">Fact Checking</div><div class="db-fs">Verify important facts</div></div></div>
      <div class="db-feat"><div class="db-ic">&#10003;</div><div>
        <div class="db-ft">Quality Report</div><div class="db-fs">Get detailed analysis</div></div></div>
      <div class="db-feat"><div class="db-ic">&#8681;</div><div>
        <div class="db-ft">DOCX Export</div><div class="db-fs">Download with Track Changes</div></div></div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

# ---------------------------------------------------------------- results
result = st.session_state.get("result")
request = st.session_state.get("request")

if result is None:
    # Empty state: teach the flow and show one real before/after line.
    st.markdown(
        """
        <div class="hz-empty">
          <h3>How your first job works</h3>
          <p style="margin:0 0 8px">1. Paste a draft (or upload a .txt / .docx) and choose a package on the left.<br>
          2. Press <b>Humanize &amp; Optimize</b>. Long documents are edited in parts, with progress shown.<br>
          3. Download the clean file, the Track Changes file, or the full client Delivery ZIP.</p>
          <p style="margin:0"><span class="hz-before">Before:</span> “Furthermore, businesses utilize numerous tools to leverage growth.”<br>
          <span class="hz-after">After:</span> “Businesses use simple tools to grow.” — same fact, plain human words.
          Use <b>Load sample text (test)</b> above to see it on a full paragraph.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
if result is not None and request is not None:
    edited = result.edited_content
    before = get_metrics(request.raw_text)
    after = get_metrics(edited)
    adv_before = get_advanced_metrics(request.raw_text)
    adv_after = get_advanced_metrics(edited)
    audit = audit_banned(edited)
    kw_total = count_keyword(edited, request.main_keyword)
    kw_first100 = keyword_in_first_100_words(edited, request.main_keyword)
    similarity = similarity_percent(request.raw_text, edited)

    report_md = build_report_markdown(
        topic=request.topic, package_tier=request.package_tier, content_type=request.content_type,
        before_words=before.word_count, after_words=after.word_count,
        before_grade=before.flesch_kincaid_grade, after_grade=after.flesch_kincaid_grade,
        before_ease=before.flesch_reading_ease, after_ease=after.flesch_reading_ease,
        sentence_variety_before=adv_before.sentence_variety, sentence_variety_after=adv_after.sentence_variety,
        keyword=request.main_keyword, keyword_count=kw_total,
        banned_passed=audit.passed, banned_hits=audit.hits, similarity=similarity,
        meta_title=result.meta_title, meta_description=result.meta_description,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Edited Output", "Before vs. After Metrics", "SEO Metadata", "Changes & Delivery"]
    )

    with tab1:
        st.markdown(edited)
        st.divider()
        docx_bytes = build_docx_bytes(edited, title=request.topic)
        c1, c2, c3 = st.columns(3)
        c1.download_button("Download .docx", docx_bytes, "humanized-content.docx",
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        c2.download_button("Download .md", to_markdown_bytes(edited), "humanized-content.md", "text/markdown")
        c3.download_button("Download .txt", to_text_bytes(edited), "humanized-content.txt", "text/plain")
        st.subheader("Ready-to-Send Client Delivery Note")
        st.code(CLIENT_DELIVERY_NOTE, language=None)
        if result.qa_warnings:
            st.warning("Editor notes: " + " · ".join(result.qa_warnings))

    with tab2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Word Count", f"{before.word_count:,} → {after.word_count:,}",
                  delta=after.word_count - before.word_count)
        m2.metric("Flesch-Kincaid Grade", f"{before.flesch_kincaid_grade:.1f} → {after.flesch_kincaid_grade:.1f}",
                  delta=round(after.flesch_kincaid_grade - before.flesch_kincaid_grade, 1), delta_color="inverse")
        m3.metric("Flesch Reading Ease", f"{before.flesch_reading_ease:.1f} → {after.flesch_reading_ease:.1f}",
                  delta=round(after.flesch_reading_ease - before.flesch_reading_ease, 1))
        # Advanced indicators: one ruled detail panel, not a second stat row.
        st.markdown(
            f"""
            <div class="hz-panel">
              <div class="hz-row"><span class="k">Sentence variety<small>Spread of sentence lengths — higher reads more human, less robotic</small></span><span class="v">{adv_before.sentence_variety:.1f} → {adv_after.sentence_variety:.1f}</span></div>
              <div class="hz-row"><span class="k">Word variety<small>Unique words ÷ total words — higher means richer vocabulary</small></span><span class="v">{adv_before.lexical_diversity:.2f} → {adv_after.lexical_diversity:.2f}</span></div>
              <div class="hz-row"><span class="k">Wording changed<small>Share of wording that differs from the original — facts are preserved</small></span><span class="v">{100 - similarity:.1f}%</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if adv_after.repeated_phrases:
            st.warning("Repeated 3-word phrases still present (robot signal): " + ", ".join(adv_after.repeated_phrases))
        st.caption("Sentence variety and word variety are local editing indicators, not an AI-detector score.")
        st.write(f"**Keyword** \"{request.main_keyword or 'None'}\": **{kw_total}** use(s) total · "
                 f"In first 100 words: **{'Yes' if kw_first100 else 'No'}**")
        if result.keyword_placements_summary:
            st.write(f"**Placement summary:** {result.keyword_placements_summary}")
        if audit.passed:
            st.success("Banned-Word Regex Audit: PASS — 0 banned words or phrases found")
        else:
            st.error(f"Banned-Word Regex Audit: FAIL — {audit.total} hit(s): "
                     + ", ".join(f"{k} ×{v}" for k, v in sorted(audit.hits.items())))
            st.caption("The auto-fix pass already tried once. Fix the listed words by hand before delivery, or run again.")

    with tab3:
        if request.package_tier != "Premium":
            st.info("SEO metadata is a Premium-tier feature. Switch the Package Tier to Premium and run again.")
        else:
            meta_title = result.meta_title or ""
            meta_desc = result.meta_description or ""
            st.text_input(f"Meta Title ({len(meta_title)} / 50–60 chars)", value=meta_title)
            st.text_area(f"Meta Description ({len(meta_desc)} / 140–160 chars)", value=meta_desc, height=90)
            if meta_title and not 50 <= len(meta_title) <= 60:
                st.warning("Meta title is outside the 50–60 character target.")
            if meta_desc and not 140 <= len(meta_desc) <= 160:
                st.warning("Meta description is outside the 140–160 character target.")
            if getattr(result, "heading_suggestions", None):
                st.write("**Suggested headings (H2/H3):**")
                for _h in result.heading_suggestions:
                    st.write(f"- {_h}")
            if request.main_keyword.strip():
                slug = "-".join(request.main_keyword.lower().split())
                st.write(f"**Suggested URL slug:** `/{slug}/`")
                density = (kw_total * len(request.main_keyword.split()) / max(after.word_count, 1)) * 100
                st.write(f"**Keyword density:** {density:.2f}% (healthy range is roughly 0.5%–1.5%)")

    with tab4:
        st.subheader("What changed")
        diff = list(difflib.ndiff(request.raw_text.split(), edited.split()))
        added = sum(1 for d in diff if d.startswith("+ "))
        removed = sum(1 for d in diff if d.startswith("- "))
        st.write(f"Words added/rewritten: **{added}** · Words removed: **{removed}** · Wording changed: **{100 - similarity:.1f}%**")
        with st.expander("See word-level diff ( + added / − removed )"):
            st.code("\n".join(d for d in diff if d[:2] in ("+ ", "- ")), language=None)
        st.divider()
        st.subheader("Client delivery package")
        tracked = build_tracked_changes_docx_bytes(request.raw_text, edited)
        zip_bytes = build_delivery_zip(
            edited_markdown=edited, original_text=request.raw_text,
            topic=request.topic, report_markdown=report_md,
        )
        d1, d2 = st.columns(2)
        d1.download_button("Track Changes .docx (Word)", tracked, "humanized-tracked-changes.docx",
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                           help="Client opens it in Word and sees every edit, and can accept/reject changes.")
        d2.download_button("Full Delivery ZIP", zip_bytes, "client-delivery-package.zip", "application/zip",
                           help="Clean .docx + Track Changes .docx + .md + .txt + Editor QA Report.")
        st.subheader("Editor QA Report (send this as your proof report)")
        st.markdown(report_md)
        st.download_button("Download QA Report (.md)", to_markdown_bytes(report_md),
                           "editor-qa-report.md", "text/markdown")
