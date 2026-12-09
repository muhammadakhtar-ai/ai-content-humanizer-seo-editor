"""Offline tests: no API key needed. Run: python -m pytest tests/ -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyzer import (  # noqa: E402
    audit_banned,
    count_keyword,
    get_advanced_metrics,
    get_metrics,
    similarity_percent,
)
from exporter import (  # noqa: E402
    build_delivery_zip,
    build_docx_bytes,
    build_report_markdown,
    build_tracked_changes_docx_bytes,
    to_text_bytes,
)
from llm_service import chunk_text  # noqa: E402
from prompts import build_repair_prompt, build_user_prompt  # noqa: E402
from schemas import EditedResult, HumanizeRequest  # noqa: E402


def test_banned_audit_catches_cliches():
    audit = audit_banned("We utilize tools and furthermore we delve deep.")
    assert not audit.passed
    assert audit.hits["utilize"] == 1
    assert audit.hits["delve"] == 1


def test_banned_audit_passes_clean_text():
    assert audit_banned("We use simple tools and write clear posts.").passed


def test_metrics_and_keyword():
    text = "Social media marketing helps small shops. Social media marketing works."
    m = get_metrics(text)
    assert m.word_count == 10
    assert count_keyword(text, "social media marketing") == 2


def test_request_rejects_empty_and_overlong():
    for bad in ["", "word " * 3501]:
        try:
            HumanizeRequest(raw_text=bad)
            raise AssertionError("should have raised")
        except Exception:
            pass


def test_prompt_and_schema():
    req = HumanizeRequest(package_tier="Premium", main_keyword="ai chatbot",
                          topic="AI", raw_text="Some raw draft text here.")
    prompt = build_user_prompt(req)
    assert "Premium" in prompt and "ai chatbot" in prompt
    result = EditedResult(edited_content="# Title\n\nClean text.")
    assert result.meta_title is None and result.qa_warnings == []


def test_docx_export_has_no_raw_hashes():
    data = build_docx_bytes("# Main Title\n\n## Section\n\nBody **bold** text.")
    assert data[:2] == b"PK"  # docx is a zip
    assert b"##" not in data
    assert to_text_bytes("## Hi\n\n- item").decode().startswith("Hi")


# --- v2 Advanced -------------------------------------------------------------

def test_chunking_respects_limit_and_keeps_all_words():
    text = "\n\n".join(" ".join(["word"] * 100) for _ in range(25))  # 2,500 words
    chunks = chunk_text(text, max_words=900)
    assert len(chunks) == 3
    assert all(len(c.split()) <= 900 for c in chunks)
    assert sum(len(c.split()) for c in chunks) == 2500


def test_advanced_metrics_and_similarity():
    text = "Short one. This is a much longer sentence with several extra words inside it today. Short again."
    adv = get_advanced_metrics(text)
    assert adv.sentence_count == 3
    assert adv.sentence_variety > 0
    assert 0 < adv.lexical_diversity <= 1
    assert similarity_percent(text, text) == 100.0
    assert similarity_percent(text, "Completely different words appear in this new version now.") < 60


def test_tracked_changes_and_delivery_zip():
    import io
    import zipfile

    tracked = build_tracked_changes_docx_bytes("The old draft was very robotic.", "The new draft sounds human.")
    assert tracked[:2] == b"PK"
    with zipfile.ZipFile(io.BytesIO(tracked)) as zf:
        xml = zf.read("word/document.xml").decode("utf-8")
    assert "<w:ins" in xml and "<w:del" in xml  # real Word tracked changes

    report = build_report_markdown(
        topic="T", package_tier="Basic", content_type="General",
        before_words=10, after_words=10, before_grade=12.0, after_grade=7.0,
        before_ease=40.0, after_ease=70.0, sentence_variety_before=2.0,
        sentence_variety_after=5.0, keyword="x", keyword_count=0,
        banned_passed=True, banned_hits={}, similarity=50.0,
        meta_title=None, meta_description=None,
    )
    assert "not an AI-detector" in report
    bundle = build_delivery_zip(edited_markdown="# Hi\n\nClean text.", original_text="Old text.",
                                topic="T", report_markdown=report)
    with zipfile.ZipFile(io.BytesIO(bundle)) as zf:
        names = set(zf.namelist())
    assert {"edited-content.docx", "edited-content-tracked-changes.docx",
            "edited-content.md", "edited-content.txt", "editor-qa-report.md"} <= names


def test_only_working_models_are_listed():
    import llm_service

    # Google retired these for new API keys (live 404 in the app, 2026-12-07).
    assert "gemini-2.5-flash" not in llm_service.AVAILABLE_MODELS
    assert "gemini-2.5-pro" not in llm_service.AVAILABLE_MODELS
    assert llm_service.DEFAULT_MODEL in llm_service.AVAILABLE_MODELS


def test_model_auto_fallback(monkeypatch):
    import llm_service

    tried: list[str] = []

    def fake_call(client, prompt, model, *args, **kwargs):
        tried.append(model)
        if model == "gemini-3.8-flash":
            raise llm_service.ModelUnavailableError("retired")
        return EditedResult(edited_content="Clean, simple text.")

    monkeypatch.setattr(llm_service, "_call_gemini", fake_call)
    monkeypatch.setattr(llm_service.genai, "Client", lambda api_key: object())
    req = HumanizeRequest(raw_text="Some short draft text.")
    out = llm_service.humanize(req, api_key="test-key", model="gemini-3.8-flash")
    assert out.edited_content == "Clean, simple text."
    assert tried == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert any("completed with 'gemini-3.5-flash-lite'" in w for w in out.qa_warnings)


def test_server_error_also_falls_back(monkeypatch):
    import llm_service

    def fake_call(client, prompt, model, *args, **kwargs):
        if model == "gemini-3.8-flash":
            raise llm_service.ServerUnavailableError("Gemini had a server problem (error 503).")
        return EditedResult(edited_content="Clean, simple text.")

    monkeypatch.setattr(llm_service, "_call_gemini", fake_call)
    monkeypatch.setattr(llm_service.genai, "Client", lambda api_key: object())
    req = HumanizeRequest(raw_text="Some short draft text.")
    out = llm_service.humanize(req, api_key="test-key", model="gemini-3.8-flash")
    assert out.edited_content == "Clean, simple text."


def test_both_models_down_shows_real_detail(monkeypatch):
    import llm_service

    def fake_call(client, prompt, model, *args, **kwargs):
        raise llm_service.ServerUnavailableError("Gemini had a server problem (error 503). Google said: overloaded")

    monkeypatch.setattr(llm_service, "_call_gemini", fake_call)
    monkeypatch.setattr(llm_service.genai, "Client", lambda api_key: object())
    req = HumanizeRequest(raw_text="Some short draft text.")
    try:
        llm_service.humanize(req, api_key="test-key", model="gemini-3.8-flash")
        raise AssertionError("should have raised")
    except llm_service.HumanizerError as exc:
        assert "503" in str(exc) and "overloaded" in str(exc)


def test_repair_prompt_and_long_request():
    prompt = build_repair_prompt("Some text with utilize in it.", ["utilize"])
    assert "utilize" in prompt and "corrected full text" in prompt
    req = HumanizeRequest(raw_text="word " * 5000, content_type="Blog Article",
                          brand_voice_sample="I write short. Clear. Direct.")
    assert req.word_count == 5000  # v2 limit allows long jobs (chunked)


def test_output_budget_scales_with_job_size():
    from llm_service import output_budget

    assert output_budget(45) == 1024  # tiny sample: minimum budget, fast
    assert output_budget(900) == 2762
    assert output_budget(3500) == 8192  # long job: capped maximum


def test_no_thinking_config_in_call():
    import inspect

    import llm_service

    # Gemini 3 models reject the older thinking-budget setting (HTTP 400).
    assert "ThinkingConfig" not in inspect.getsource(llm_service._call_gemini)


def test_deep_humanize_pass(monkeypatch):
    import llm_service
    from prompts import build_deep_chunk_prompt

    req0 = HumanizeRequest(raw_text="Some short draft text here.")
    prompt = build_deep_chunk_prompt(req0, "Some short draft text here.", "Pass one draft.")
    assert "DEEP second editorial pass" in prompt
    assert "PASS 2 OBJECTIVES" in prompt
    assert "Pass one draft." in prompt

    seen_temps: list[float] = []

    def fake_call(client, prompt, model, *args, **kwargs):
        seen_temps.append(kwargs.get("temperature", 0.6))
        if "DEEP second editorial pass" in prompt:
            return EditedResult(edited_content="Deep result. Short. Then a longer, natural sentence follows here.")
        return EditedResult(edited_content="Standard edited text.")

    monkeypatch.setattr(llm_service, "_call_gemini", fake_call)
    monkeypatch.setattr(llm_service.genai, "Client", lambda api_key: object())
    req = HumanizeRequest(raw_text="Some short draft text.")
    out = llm_service.humanize(req, api_key="test-key", deep=True)
    assert out.edited_content.startswith("Deep result.")
    assert 0.85 in seen_temps  # deep pass runs hotter for more variety


def test_quota_error_falls_back_to_other_model(monkeypatch):
    import llm_service

    def fake_call(client, prompt, model, *args, **kwargs):
        if model == "gemini-3.8-flash":
            raise llm_service.RateLimitError("Gemini rate limit reached (error 429).")
        return EditedResult(edited_content="Clean, simple text.")

    monkeypatch.setattr(llm_service, "_call_gemini", fake_call)
    monkeypatch.setattr(llm_service.genai, "Client", lambda api_key: object())
    req = HumanizeRequest(raw_text="Some short draft text.")
    out = llm_service.humanize(req, api_key="test-key", model="gemini-3.8-flash")
    assert out.edited_content == "Clean, simple text."
    assert any("gemini-3.5-flash-lite" in w for w in out.qa_warnings)


def test_master_prompt_rules_merged():
    from analyzer import audit_banned
    from prompts import SYSTEM_PROMPT

    # New banned terms from the magazine-editor master prompt are audited.
    audit = audit_banned("A robust, comprehensive platform featuring dashboards.")
    assert audit.hits["robust"] >= 1 and audit.hits["featuring"] >= 1
    assert "participle clauses" in SYSTEM_PROMPT
    assert "Output ONLY the rewritten text" in SYSTEM_PROMPT


def test_veteran_editor_rules_merged():
    from analyzer import audit_banned
    from prompts import CONTENT_TYPE_GUIDANCE, SYSTEM_PROMPT

    audit = audit_banned("This bridges the gap and goes beyond prototypes.")
    assert audit.hits["bridges the gap"] >= 1
    assert audit.hits["beyond prototypes"] >= 1
    assert "Never merge headings" in SYSTEM_PROMPT
    assert "Stack:" in SYSTEM_PROMPT
    assert "Portfolio / CV" in CONTENT_TYPE_GUIDANCE


def test_technical_writer_prompt_merged():
    from analyzer import audit_banned
    from prompts import SYSTEM_PROMPT

    audit = audit_banned("Driving innovation and bridging the gap daily.")
    assert audit.hits["driving innovation"] >= 1
    assert audit.hits["bridging the gap"] >= 1
    assert "point of view" in SYSTEM_PROMPT.lower()


def test_max_burstiness_prompt_merged():
    from prompts import SYSTEM_PROMPT

    # The copy-editor prompt (2026-12-09) superseded the earlier wordings.
    assert "Plain English & Human Cadence" in SYSTEM_PROMPT
    assert "contrast-frame" in SYSTEM_PROMPT


def test_few_shot_examples_wired():
    from prompts import FEW_SHOT_EXAMPLES, build_chunk_prompt
    from schemas import HumanizeRequest

    assert "Most of my work goes into building AI apps" in FEW_SHOT_EXAMPLES
    req = HumanizeRequest(raw_text="Draft text here.")
    prompt = build_chunk_prompt(req, "Draft text here.", 1, 1)
    assert "EXAMPLES OF HOW TO REWRITE" in prompt
    assert prompt.index("EXAMPLES OF HOW TO REWRITE") < prompt.index("SOURCE TEXT:")


def test_plain_prompt_and_examples_aligned():
    from prompts import FEW_SHOT_EXAMPLES, SYSTEM_PROMPT

    assert "ZERO em-dashes" in SYSTEM_PROMPT
    # The examples must obey the same rules they teach.
    assert "—" not in FEW_SHOT_EXAMPLES
    assert "Instead of people" not in FEW_SHOT_EXAMPLES


def test_busy_server_gets_one_patience_retry(monkeypatch):
    import llm_service

    monkeypatch.setattr(llm_service.time, "sleep", lambda seconds: None)
    calls = {"n": 0}

    def fake_call(client, prompt, model, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:  # both models busy in round one
            raise llm_service.ServerUnavailableError("Gemini had a server problem (error 503).")
        return EditedResult(edited_content="Recovered text.")

    monkeypatch.setattr(llm_service, "_call_gemini", fake_call)
    monkeypatch.setattr(llm_service.genai, "Client", lambda api_key: object())
    req = HumanizeRequest(raw_text="Some short draft text.")
    out = llm_service.humanize(req, api_key="test-key")
    assert out.edited_content == "Recovered text."
    assert calls["n"] == 3  # 2 failures + 1 patience retry


def test_rule_seven_removed_at_user_order():
    from prompts import HUMANIZER_SYSTEM_PROMPT, SYSTEM_PROMPT

    # Removed 2026-12-07 at his explicit choice: exactly the 6-rule text.
    assert "Vary paragraph size slightly" not in SYSTEM_PROMPT
    assert HUMANIZER_SYSTEM_PROMPT.startswith("You are a senior human copy editor.")
    assert "6. Output Discipline" in HUMANIZER_SYSTEM_PROMPT
    assert "point of view" in SYSTEM_PROMPT.lower()  # POV rule lives in the addendum


def test_patience_retry_respects_progress_contract(monkeypatch):
    """Regression: v20 called on_progress with a text string and crashed
    the app with TypeError. Progress is (done, total) ONLY; status text
    travels on the separate on_status callback."""
    import llm_service

    monkeypatch.setattr(llm_service.time, "sleep", lambda seconds: None)
    calls = {"n": 0}
    progress_events: list[tuple[int, int]] = []
    status_events: list[str] = []

    def strict_progress(done: int, total: int) -> None:
        assert isinstance(done, int) and isinstance(total, int)
        progress_events.append((done, total))

    def fake_call(client, prompt, model, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise llm_service.ServerUnavailableError("Gemini had a server problem (error 503).")
        return EditedResult(edited_content="Recovered text.")

    monkeypatch.setattr(llm_service, "_call_gemini", fake_call)
    monkeypatch.setattr(llm_service.genai, "Client", lambda api_key: object())
    req = HumanizeRequest(raw_text="Some short draft text.")
    out = llm_service.humanize(
        req, api_key="test-key", on_progress=strict_progress,
        on_status=status_events.append,
    )
    assert out.edited_content == "Recovered text."
    assert status_events and "Waiting 30 seconds" in status_events[0]


def test_all_content_types_are_schema_valid():
    """Regression: 'Portfolio / CV' was added to the UI dropdown and the
    prompt guidance but NOT to the schema Literal, so selecting it crashed
    the job with a validation error. Every guidance type must be valid."""
    from typing import get_args

    from prompts import CONTENT_TYPE_GUIDANCE
    from schemas import ContentType, HumanizeRequest

    for content_type in get_args(ContentType):
        req = HumanizeRequest(raw_text="Some draft text.", content_type=content_type)
        assert req.content_type == content_type
    for guided in CONTENT_TYPE_GUIDANCE:
        assert guided in get_args(ContentType), f"{guided} has guidance but is not schema-valid"


def test_chunk_prompt_template_and_targets():
    from prompts import build_chunk_prompt

    chunk = " ".join(["word"] * 200)
    req = HumanizeRequest(raw_text=chunk, package_tier="Standard", main_keyword="ai tools",
                          secondary_keywords="editing, seo", strength_percent=70)
    prompt = build_chunk_prompt(req, chunk, 2, 3)
    assert "Rewrite Part 2 of 3" in prompt
    assert "Humanization Strength: 70%" in prompt
    assert "~200 words (strictly between 180 and 220 words)" in prompt
    assert "Secondary Keywords: editing, seo" in prompt
    assert "{chunk_text}" not in prompt and "{strength}" not in prompt


def test_seo_metadata_premium_pass(monkeypatch):
    import llm_service
    from schemas import SeoMetadataResult

    def fake_call(client, prompt, model, *args, **kwargs):
        if kwargs.get("schema") is SeoMetadataResult:
            return SeoMetadataResult(
                metaTitle="AI Tools for Writers Who Edit Fast Daily",
                metaDescription="Learn how simple AI tools help writers edit drafts faster, keep facts accurate, and publish clean content readers trust. Read the full guide today.",
                headingSuggestions=["Why Writers Use AI Tools", "Editing With AI Tools"],
            )
        return EditedResult(edited_content="Clean edited text.")

    monkeypatch.setattr(llm_service, "_call_gemini", fake_call)
    monkeypatch.setattr(llm_service.genai, "Client", lambda api_key: object())
    req = HumanizeRequest(raw_text="Some short draft text.", package_tier="Premium", main_keyword="ai tools")
    out = llm_service.humanize(req, api_key="test-key")
    assert out.meta_title == "AI Tools for Writers Who Edit Fast Daily"
    assert out.heading_suggestions == ["Why Writers Use AI Tools", "Editing With AI Tools"]


def test_contrast_frame_phrases_audited():
    from analyzer import audit_banned

    audit = audit_banned("This is more than just a tool, and it helps not only writers but editors.")
    assert audit.hits.get("more than just", 0) >= 1
    assert audit.hits.get("not only", 0) >= 1
