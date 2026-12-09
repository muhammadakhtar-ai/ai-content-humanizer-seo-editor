"""Pydantic schemas for the AI Content Humanizer + SEO Editor.

Single source of truth for request validation and for Gemini's
structured (JSON) output via ``response_schema``.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

PackageTier = Literal["Basic", "Standard", "Premium"]
Tone = Literal["Professional", "Friendly", "Conversational Blog"]
ContentType = Literal[
    "Blog Article", "LinkedIn Post", "Product Description",
    "Website Copy", "Email / Newsletter", "Cover Letter", "General",
    "Portfolio / CV",
]

# v2 (Advanced): long documents are processed in chunks, so the job
# limit rises from 3,500 to 12,000 words (Fiverr Premium packages go
# up to 5,000+ words; agencies send full guides and ebooks).
MAX_WORDS = 12000
CHUNK_WORDS = 900


class HumanizeRequest(BaseModel):
    """Validated user input for one humanize job."""

    package_tier: PackageTier = "Basic"
    topic: str = Field(default="", max_length=300)
    main_keyword: str = Field(default="", max_length=200)
    secondary_keywords: str = Field(default="", max_length=500)
    strength_percent: int = Field(default=70, ge=0, le=100)
    target_tone: Tone = "Professional"
    target_audience: str = Field(default="General", max_length=200)
    content_type: ContentType = "General"
    brand_voice_sample: str = Field(
        default="", max_length=6000,
        description="Optional sample of the client's own writing; the edit should match its voice.",
    )
    raw_text: str

    @field_validator("raw_text")
    @classmethod
    def _raw_text_not_empty_and_within_limit(cls, value: str) -> str:
        text = (value or "").strip()
        if not text:
            raise ValueError("Raw text is empty. Paste or upload some content first.")
        count = len(text.split())
        if count > MAX_WORDS:
            raise ValueError(
                f"Text is {count:,} words. The limit is {MAX_WORDS:,} words per job. "
                "Please split longer articles into two jobs."
            )
        return text

    @property
    def word_count(self) -> int:
        return len(self.raw_text.split())


class EditedResult(BaseModel):
    """Deterministic JSON the Gemini model must return.

    Passed directly as Gemini's ``response_schema`` in llm_service.py.
    """

    edited_content: str = Field(
        description="Full publication-ready edited text, Markdown headings allowed."
    )
    meta_title: str | None = Field(
        default=None,
        description="Premium only: 50-60 character SEO meta title incl. the main keyword. Null otherwise.",
    )
    meta_description: str | None = Field(
        default=None,
        description="Premium only: 140-155 character meta description incl. keyword and a call to action. Null otherwise.",
    )
    keyword_placements_summary: str = Field(
        default="",
        description="Short summary of where the main keyword was placed (or why it was not used).",
    )
    qa_warnings: list[str] = Field(
        default_factory=list,
        description="Any ambiguity, missing fact, or issue the editor noticed in the source text.",
    )
    heading_suggestions: list[str] = Field(
        default_factory=list,
        description="Premium only: 3-5 suggested H2/H3 headings from the SEO metadata pass.",
    )


class SeoMetadataResult(BaseModel):
    """Strict JSON returned by the dedicated SEO metadata call (Premium).

    Field names match the required JSON keys exactly: metaTitle,
    metaDescription, headingSuggestions.
    """

    metaTitle: str = ""
    metaDescription: str = ""
    headingSuggestions: list[str] = Field(default_factory=list)
