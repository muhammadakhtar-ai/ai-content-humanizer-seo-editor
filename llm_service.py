"""Gemini client wrapper using the official ``google-genai`` SDK.

Never uses the deprecated ``google-generativeai`` library.
Structured output is enforced with the Pydantic ``EditedResult`` schema.
Retries are bounded (max 2): a quota or rate-limit error must surface
to the user, never loop forever.

v2 Advanced additions:
- Long-document chunking: jobs up to 12,000 words are split on
  paragraph boundaries into ~900-word chunks and edited in sequence.
- Auto-fix loop: if the deterministic banned-word audit fails on the
  rewrite, ONE targeted repair call removes only those terms, then
  the audit is run again by the caller.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable

from google import genai
from google.genai import errors, types
from pydantic import ValidationError

from analyzer import audit_banned
from prompts import SYSTEM_PROMPT, build_chunk_prompt, build_deep_chunk_prompt, build_repair_prompt, build_seo_metadata_prompt
from schemas import CHUNK_WORDS, EditedResult, HumanizeRequest, SeoMetadataResult

# Models shown in the UI — ONLY models that work for new API keys.
# Google retired gemini-2.5-flash, gemini-2.5-pro and gemini-2.0-flash
# for new users (HTTP 404: "no longer available to new users"). No code
# can revive a retired model, so they were REMOVED from this list on
# 2026-12-07 after a live 404 in the app. The two models below are the
# replacements Google itself named in its error messages, and the
# auto-fallback in humanize() switches between them if one is down.
AVAILABLE_MODELS: list[str] = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]
DEFAULT_MODEL = AVAILABLE_MODELS[0]

_MAX_RETRIES = 2
_RETRY_WAIT_SECONDS = 2
# Hard per-call timeout (milliseconds). Without it, one slow/hung model
# can block the job for many minutes before the fallback ever gets a
# chance — this was the "takes too much time" bug.
_CALL_TIMEOUT_MS = 120_000


def output_budget(word_count: int) -> int:
    """max_output_tokens sized to the job, not a flat 8192.

    A 45-word sample does not need an 8,192-token budget; an oversized
    budget makes Gemini generate (and bill time) far longer than the
    text needs. ~2.5 tokens per word + headroom, clamped to [1024, 8192].
    """
    return min(8192, max(1024, int(word_count * 2.5) + 512))

ProgressCallback = Callable[[int, int], None]
StatusCallback = Callable[[str], None]


class HumanizerError(RuntimeError):
    """User-friendly error raised for any Gemini failure."""


class ModelUnavailableError(HumanizerError):
    """The chosen model is retired/unavailable for this API key (400/404).

    humanize() catches this and automatically tries the next model in
    AVAILABLE_MODELS instead of failing the whole job.
    """


class RateLimitError(HumanizerError):
    """Quota/rate limit (429). Quotas in AI Studio are PER MODEL, so the
    other model often still has quota — humanize() falls back on this."""


class ServerUnavailableError(HumanizerError):
    """Gemini returned a 5xx server error after retries.

    Also triggers the auto-fallback in humanize(): the other model is
    served by a different pool, so it often answers when one is down.
    """


def _api_detail(exc: Exception) -> str:
    """Short, safe detail from a Google error (never includes the API key)."""
    msg = str(getattr(exc, "message", "") or exc)[:220].strip()
    return f" Google said: {msg}" if msg else ""


def chunk_text(text: str, max_words: int = CHUNK_WORDS) -> list[str]:
    """Split on paragraph boundaries into chunks of <= max_words words.

    A single paragraph longer than max_words is hard-split by words so
    no chunk ever exceeds the limit.
    """
    paragraphs = [p for p in (text or "").split("\n\n") if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    for para in paragraphs:
        words = para.split()
        if len(words) > max_words:  # oversized paragraph: flush + hard-split
            if current:
                chunks.append("\n\n".join(current))
                current, current_words = [], 0
            for i in range(0, len(words), max_words):
                chunks.append(" ".join(words[i:i + max_words]))
            continue
        if current_words + len(words) > max_words and current:
            chunks.append("\n\n".join(current))
            current, current_words = [], 0
        current.append(para)
        current_words += len(words)
    if current:
        chunks.append("\n\n".join(current))
    return chunks or [text]


def _parse_response(response: object) -> EditedResult:
    """Prefer the SDK-parsed object; fall back to parsing JSON text."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, EditedResult):
        return parsed
    if isinstance(parsed, dict):
        return EditedResult.model_validate(parsed)
    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise HumanizerError(
            "Gemini returned an empty reply. Please try again, or shorten the text."
        )
    try:
        return EditedResult.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HumanizerError(
            "Gemini returned a reply in an unexpected format. Please run it again."
        ) from exc


def _call_gemini(
    client: genai.Client, prompt: str, model: str, word_count: int = 900,
    temperature: float = 0.6, schema: type[EditedResult] | type[SeoMetadataResult] = EditedResult,
):
    """One structured Gemini call with bounded retries and friendly errors."""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=temperature,  # 0.6 standard; 0.85 for the deep pass (more variety)
        max_output_tokens=output_budget(word_count),
        response_mime_type="application/json",
        response_schema=schema,
        # NOTE: no thinking config on purpose. Gemini 3 models reject
        # the older thinking-budget setting with HTTP 400 (invalid
        # argument) — confirmed live 2026-12-07. Correct beats fast.
    )
    last_error: Exception | None = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=config)
            return _parse_response(response)
        except errors.APIError as exc:
            last_error = exc
            status = getattr(exc, "code", None)
            detail = _api_detail(exc)
            if status == 429 and attempt < 1:
                time.sleep(_RETRY_WAIT_SECONDS)
                continue
            if status == 429:
                raise RateLimitError(
                    "Gemini rate limit reached (error 429). Wait a minute and try again. "
                    "If this keeps happening, your API quota may be finished." + detail
                ) from exc
            if status in (400, 404):
                raise ModelUnavailableError(
                    f"Gemini rejected the request (error {status}). The model \"{model}\" is not "
                    "available for your API key." + detail
                ) from exc
            if status == 403:
                raise HumanizerError(
                    "Gemini refused the API key (error 403). Check that the key in .env is correct "
                    "and that the Gemini API is enabled for it in Google AI Studio." + detail
                ) from exc
            if status is not None and status >= 500 and attempt < _MAX_RETRIES:
                time.sleep(_RETRY_WAIT_SECONDS * (attempt + 1))
                continue
            if status is not None and status >= 500:
                raise ServerUnavailableError(
                    f"Gemini had a server problem (error {status})." + detail
                ) from exc
            raise HumanizerError(
                f"Gemini returned an unexpected error (error {status})." + detail
            ) from exc
        except HumanizerError:
            raise
        except Exception as exc:  # network timeout, connection reset, etc.
            last_error = exc
            if attempt < _MAX_RETRIES:
                time.sleep(_RETRY_WAIT_SECONDS)
                continue
            raise HumanizerError("Could not reach Gemini. Check your internet connection and try again.") from exc
    raise HumanizerError("Gemini did not respond. Please try again.") from last_error


def humanize(
    req: HumanizeRequest,
    api_key: str,
    model: str = DEFAULT_MODEL,
    on_progress: ProgressCallback | None = None,
    deep: bool = False,
    on_status: StatusCallback | None = None,
) -> EditedResult:
    """Run one humanize job (chunked when long) + the auto-fix repair pass."""
    if not api_key or not api_key.strip():
        raise HumanizerError("No Gemini API key found. Add it in the sidebar or in your .env / secrets.")

    try:
        client = genai.Client(
            api_key=api_key.strip(),
            http_options=types.HttpOptions(timeout=_CALL_TIMEOUT_MS),
        )
    except TypeError:  # older SDK without HttpOptions timeout support
        client = genai.Client(api_key=api_key.strip())
    chunks = chunk_text(req.raw_text)
    total = len(chunks)

    edited_parts: list[str] = []
    deep_applied = False
    first_result: EditedResult | None = None
    summaries: list[str] = []
    warnings: list[str] = []

    # Auto-fallback: try the selected model first, then every other
    # available model, until one answers. Once a model works, it is
    # used for the whole job (all chunks + the repair pass).
    candidates = [model] + [m for m in AVAILABLE_MODELS if m != model]
    active_model = model

    for idx, chunk in enumerate(chunks, start=1):
        prompt = build_chunk_prompt(req, chunk, idx, total)
        if idx == 1:
            result = None
            failures: list[str] = []
            last_unavailable: HumanizerError | None = None
            saw_server_error = False
            for candidate in candidates:
                try:
                    result = _call_gemini(client, prompt, candidate, word_count=len(chunk.split()))
                    active_model = candidate
                    break
                except (ModelUnavailableError, ServerUnavailableError, RateLimitError) as exc:
                    failures.append(f"{candidate}: {exc}")
                    last_unavailable = exc
                    if isinstance(exc, ServerUnavailableError):
                        saw_server_error = True
                    continue
            if result is None and saw_server_error:
                # A 503 "high demand" spike is usually temporary and often
                # clears within a minute. Wait, then give the last model
                # one final chance before failing the whole job.
                if on_status:
                    on_status("Google's server is busy. Waiting 30 seconds, then one final try...")
                time.sleep(30)
                try:
                    result = _call_gemini(
                        client, prompt, candidates[-1], word_count=len(chunk.split())
                    )
                    active_model = candidates[-1]
                except HumanizerError as exc:
                    failures.append(f"{candidates[-1]} (final retry): {exc}")
            if result is None:
                # Surface EVERY model's real Google detail so the problem
                # can be diagnosed instead of guessed.
                raise HumanizerError(
                    "Both Gemini models failed for this job. " + " | ".join(failures)
                ) from last_unavailable
            if active_model != model:
                warnings.append(
                    f"Model '{model}' did not answer, so this job was "
                    f"completed with '{active_model}' instead. No action needed."
                )
        else:
            result = _call_gemini(client, prompt, active_model, word_count=len(chunk.split()))
        if deep:
            try:
                refined = _call_gemini(
                    client, build_deep_chunk_prompt(req, chunk, result.edited_content),
                    active_model, word_count=len(chunk.split()), temperature=0.85,
                )
                if refined.edited_content.strip():
                    result = result.model_copy(update={"edited_content": refined.edited_content})
                    deep_applied = True
            except HumanizerError:
                warnings.append(
                    "Deep pass could not run on one part; the standard edit was kept for that part."
                )
        edited_parts.append(result.edited_content.strip())
        if first_result is None:
            first_result = result
        if result.keyword_placements_summary:
            summaries.append(result.keyword_placements_summary)
        warnings.extend(result.qa_warnings)
        if on_progress:
            on_progress(idx, total)

    assert first_result is not None  # chunk_text always yields >= 1 chunk
    combined = EditedResult(
        edited_content="\n\n".join(edited_parts),
        meta_title=first_result.meta_title,
        meta_description=first_result.meta_description,
        keyword_placements_summary=(" ".join(summaries) + (" Deep humanize pass applied." if deep_applied else "")).strip(),
        qa_warnings=warnings,
    )

    # --- Auto-fix loop: one targeted repair if the audit fails --------------
    audit = audit_banned(combined.edited_content)
    if not audit.passed:
        try:
            repaired = _call_gemini(
                client, build_repair_prompt(combined.edited_content, list(audit.hits)), active_model,
                word_count=len(combined.edited_content.split())
            )
            if repaired.edited_content.strip():
                combined = combined.model_copy(update={
                    "edited_content": repaired.edited_content,
                    "keyword_placements_summary": (
                        combined.keyword_placements_summary + " Auto-fix pass applied for banned terms."
                    ).strip(),
                })
        except HumanizerError:
            combined.qa_warnings.append(
                "Auto-fix pass could not run; some banned words may remain — see the audit tab."
            )
    # --- Premium: dedicated SEO metadata pass on the FINAL text ------------
    if req.package_tier == "Premium":
        try:
            meta = _call_gemini(
                client, build_seo_metadata_prompt(req, combined.edited_content),
                active_model, word_count=len(combined.edited_content.split()),
                temperature=0.4, schema=SeoMetadataResult,
            )
            updates = {}
            if meta.metaTitle.strip():
                updates["meta_title"] = meta.metaTitle.strip()
            if meta.metaDescription.strip():
                updates["meta_description"] = meta.metaDescription.strip()
            if meta.headingSuggestions:
                updates["heading_suggestions"] = [h.strip() for h in meta.headingSuggestions if h.strip()][:5]
            if updates:
                combined = combined.model_copy(update=updates)
        except HumanizerError:
            combined.qa_warnings.append(
                "SEO metadata pass could not run; the standard metadata was kept."
            )
    return combined
