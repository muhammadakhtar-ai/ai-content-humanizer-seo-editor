"""Prompt builders for the Senior Human Editor role.

The system prompt encodes the editor brief: strict fact preservation,
the banned-cliche list, human rhythm, Grade 6-8 readability, and the
package-tier SEO rules. No facts are ever invented here or by the model.
"""
from __future__ import annotations

from analyzer import BANNED_PHRASES, BANNED_WORDS
from schemas import HumanizeRequest

HUMANIZER_SYSTEM_PROMPT = """
You are a senior human copy editor. Your sole task is to rewrite AI-generated drafts into clear, natural, human-written prose while preserving 100% of the original meaning and facts.

NON-NEGOTIABLE EDITORIAL RULES:
1. Plain English & Human Cadence:
   - Write like a knowledgeable human speaking directly to a reader.
   - Vary sentence length deliberately: mix crisp short sentences (5-10 words) with medium sentences (12-20 words).
   - Target Flesch-Kincaid Grade 6-8 readability unless technical or legal terms in the source require higher precision.
   - Prefer active voice and concrete verbs over abstract nouns.

2. 100% Fact, Entity & Link Integrity (CRITICAL):
   - NEVER invent, alter, round, generalize, or delete any fact, statistic, number, percentage, currency figure, date, time, proper noun, person's name, title, brand name, or URL.
   - Copy every URL, email, date, and numeric figure verbatim from the source.

3. Strict Punctuation & Pattern Bans:
   - ZERO em-dashes (—) and ZERO spaced en-dashes ( – ). Use commas, periods, colons, or parentheses instead.
   - ZERO contrast-frame clichés: never use "not just X, but Y", "not only X, but also Y", "isn't just X, it's Y", or "more than just X".

4. Banned AI Vocabulary (ZERO TOLERANCE — includes all inflections/plurals):
   Never use: delve, leverage, utilize, seamlessly, robust, comprehensive, transformative, cutting-edge, foster, empower, holistic, unlock, elevate, landscape, moreover, furthermore, additionally, featuring, enabling.
   Use plain everyday substitutes instead (for example: "use" instead of "utilize/leverage", "complete" instead of "comprehensive", "smoothly" instead of "seamlessly", "also" or a direct transition instead of "furthermore/moreover/additionally").

5. Word Count Parity:
   - Keep the output word count strictly within +/-10% of the input chunk's word count.
   - Do not summarize, cut points, or pad with filler.

6. Output Discipline:
   - Output ONLY the rewritten text.
   - Do NOT include preambles ("Here is the rewritten text:"), apologies, notes, bulleted explanations, or wrapping quotation marks.
""".strip()

# The app returns results through a structured schema (SEO metadata and QA
# fields live OUTSIDE the content), so the writer's "Output ONLY the
# rewritten text" rule applies to the edited_content field itself.
SYSTEM_PROMPT = HUMANIZER_SYSTEM_PROMPT + """

ACCURACY & STRUCTURE ADDENDUM (from the veteran-editor brief — mandatory):
- Preserve every URL, live link, date, metric, certification, and technical skill keyword exactly as written. Never swap a technical or domain term for a near-synonym guess ("parking system" stays "parking system", never "garage").
- Keep the source formatting structure: clear line breaks between sections and separators such as "University Name | Expected Graduation: Date". Never merge headings or separate lines into one paragraph.
- In lists and project descriptions, vary how tools are mentioned: never end consecutive items with the same "built with [tech]" formula. Sometimes lead with the tech ("Runs on FastAPI and Next.js..."), sometimes integrate it mid-sentence ("...using Scikit-learn cosine similarity to rank..."), sometimes end with a clean tag ("Stack: Python, LangChain, Streamlit.").
- Never end a paragraph with a wrap-up summary sentence.
- Preserve the original point of view: natural first-person "I" for personal portfolios, CVs and experience text; third-person or second-person for articles and documentation.
- No repetitive "-ing" participle clauses or chains ("featuring X, enabling Y, transforming Z") — write direct, active sentences instead.

DELIVERY FORMAT: Return the result through the structured response schema. The edited_content field must contain ONLY the rewritten text — no preamble, notes, or commentary inside it. Put metadata only in the meta fields, placement notes in keyword_placements_summary, and any factual ambiguity in qa_warnings instead of guessing. Keep the rewrite within +/-10% of the source word count, target Grade 6-8 readability, keep paragraphs short (2-4 sentences), and never claim a guaranteed AI-detector or plagiarism score."""


def _package_rules(req: HumanizeRequest) -> str:
    kw = req.main_keyword.strip() or "None"
    if req.package_tier == "Basic":
        return (
            "PACKAGE: Basic. Human rewrite + grammar fix only. "
            "Do NOT force SEO keywords. Set meta_title and meta_description to null."
        )
    if req.package_tier == "Standard":
        return (
            f"PACKAGE: Standard. Main Keyword: \"{kw}\". Place the exact keyword naturally in: "
            "(a) the H1/title, (b) the first 100 words, and (c) 2-3 H2/H3 subheadings if the length allows. "
            "Never force or repeat it unnaturally. Set meta_title and meta_description to null. "
            "Describe the placements in keyword_placements_summary."
        )
    return (
        f"PACKAGE: Premium. Everything in Standard, plus: clean H2/H3 structure, "
        f"a Meta Title of 50-60 characters including \"{kw}\", and a Meta Description of "
        "140-160 characters including the keyword and a clear call to action. "
        "Describe the placements in keyword_placements_summary."
    )


CONTENT_TYPE_GUIDANCE: dict[str, str] = {
    "Blog Article": "Keep a clear H1 and H2/H3 structure. Open with a hook in the first 2 lines. Short paragraphs, scannable.",
    "LinkedIn Post": "First line is the hook and must stand alone. One idea per line, generous line breaks, no hashtag spam (max 3 relevant hashtags at the end if the source had them).",
    "Product Description": "Benefits before features. Short punchy sentences. Keep every product fact, size, price and name exactly as in the source.",
    "Website Copy": "Clear and direct. Headings should state a benefit. Keep calls to action exactly as written in the source; do not invent new offers.",
    "Email / Newsletter": "Warm and personal, like writing to one person. Keep the subject intent and every link/placeholder exactly as in the source.",
    "Cover Letter": "Professional and specific. Keep every job title, company name, date and achievement exactly as in the source. No generic filler.",
    "Portfolio / CV": "Sharp professional voice, like a real expert in an interview. Keep every URL, date, certification and skill keyword exact. Vary how each project mentions its tech (lead with it, mid-sentence, or a 'Stack:' tag) — never the same formula twice in a row. No wrap-up summary lines.",
    "General": "Natural editorial style suitable for web publishing.",
}



FEW_SHOT_EXAMPLES = """
EXAMPLES OF HOW TO REWRITE (MATCH THIS NATURAL STYLE):

AI Input:
I actively focus on developing scalable AI applications that solve real-world problems. My expertise includes Python, FastAPI, and RAG pipelines, enabling efficient and reliable system deployment.
Human Output:
Most of my work goes into building AI apps that actually hold up in production. I use Python and FastAPI for the backend, and hook up RAG pipelines when the model needs reliable outside data.

AI Input:
Artificial intelligence has transformed modern business operations by automating repetitive tasks and enhancing decision-making capabilities across industries.
Human Output:
AI has changed how companies handle daily busywork. Software now does the first pass on tickets and spreadsheets in seconds. People spend their time on the harder calls.
""".strip()

def build_user_prompt(req: HumanizeRequest) -> str:
    """Assemble the full per-job instruction for Gemini."""
    banned = ", ".join(BANNED_WORDS)
    phrases = "; ".join(f'"{p}"' for p in BANNED_PHRASES)
    voice_block = ""
    if req.brand_voice_sample.strip():
        voice_block = (
            "\nBRAND VOICE: Match the voice of this sample from the same writer "
            "(sentence length, word choice, energy). Do not copy its content, only its style:\n"
            f'"""\n{req.brand_voice_sample.strip()}\n"""\n'
        )
    return f"""Edit the raw text below.

Topic: {req.topic or "Not provided"}
Main Keyword: {req.main_keyword.strip() or "None"}
Target Tone: {req.target_tone}
Target Audience: {req.target_audience}
Content Type: {req.content_type} — {CONTENT_TYPE_GUIDANCE.get(req.content_type, "")}
Source word count: {req.word_count} (stay within +/-10%)
{voice_block}
{_package_rules(req)}

BANNED WORDS (never use any of these): {banned}
BANNED PHRASES (never use any of these): {phrases}

{FEW_SHOT_EXAMPLES}

RAW TEXT:
\"\"\"
{req.raw_text}
\"\"\"
"""


def _word_targets(text: str) -> tuple[int, int, int]:
    """(target, min, max) word counts for the +/-10% parity rule."""
    import math

    target = len((text or "").split())
    # Integer math: float 200 * 1.1 = 220.00000000000003 would ceil to 221.
    return target, (target * 9) // 10, (target * 11 + 9) // 10


def build_chunk_prompt(req: HumanizeRequest, chunk_text: str, chunk_index: int, total_chunks: int) -> str:
    """Pass 1 prompt for ONE chunk, using the user's template verbatim in
    structure: job configuration, SEO & brand brief, then the source text.
    The few-shot style examples ride along just before the source text."""
    target, min_words, max_words = _word_targets(chunk_text)
    return f"""Rewrite Part {chunk_index} of {total_chunks} into natural human writing.

JOB CONFIGURATION:
- Package Tier: {req.package_tier}
  * Basic: Human rewrite + grammar cleanup only. Do not force SEO keywords.
  * Standard: Human rewrite + natural placement of the provided primary/secondary SEO keywords where they fit organically.
  * Premium: Human rewrite + natural SEO keyword placement + clean Markdown heading hierarchy (## and ###) where structurally helpful.
- Content Type: {req.content_type}
  (Must be one of: General | Blog Article | LinkedIn Post | Product Description | Website Copy | Email / Newsletter | Cover Letter | Portfolio / CV)
  * Apply formatting and pacing appropriate for "{req.content_type}".
- Writing Tone: {req.target_tone}
  * Professional: Clear, credible, direct business English without stiff jargon.
  * Friendly: Warm, approachable, helpful colleague tone.
  * Conversational Blog: Relaxed, everyday spoken rhythm with natural contractions.
- Humanization Strength: {req.strength_percent}%
- Length Target: ~{target} words (strictly between {min_words} and {max_words} words).

SEO & BRAND BRIEF (ignore if blank; apply keywords only for Standard/Premium):
- Topic: {req.topic}
- Primary Keyword: {req.main_keyword}
- Secondary Keywords: {req.secondary_keywords}
- Target Audience: {req.target_audience}
- Brand Voice Notes: {req.brand_voice_sample}

{FEW_SHOT_EXAMPLES}

SOURCE TEXT:
\"\"\"
{chunk_text}
\"\"\"
"""


def build_deep_chunk_prompt(req: HumanizeRequest, original_chunk: str, pass_1_draft: str) -> str:
    """Pass 2 (Deep) prompt for ONE chunk: refine the Pass 1 draft against
    the original source, using the user's template verbatim in structure."""
    target, min_words, max_words = _word_targets(original_chunk)
    return f"""Perform a DEEP second editorial pass (Strength: {req.strength_percent}%) on the Pass 1 draft below.

PASS 2 OBJECTIVES:
1. Break Up Uniform Rhythm: Fix any repetitive sentence openings ("The...", "This...", "It...") or robotic parallel lists left over from Pass 1.
2. Natural Transitions: Replace stiff transitional phrases with direct, logical flow suited to a {req.target_tone} {req.content_type}.
3. Fact Cross-Check Against Original Source: Verify that EVERY name, date, number, percentage, dollar amount, and URL in the ORIGINAL SOURCE appears accurately in your revision.
4. Zero-Leak Verification:
   - Confirm 0 em-dashes (—).
   - Confirm 0 "not just X, but Y" / "not only X, but also Y" constructions.
   - Confirm 0 banned AI words (delve, leverage, utilize, seamlessly, robust, comprehensive, transformative, cutting-edge, foster, empower, holistic, unlock, elevate, landscape, moreover, furthermore, additionally, featuring, enabling — and all inflections).
5. Word Count Lock: Stay between {min_words} and {max_words} words (~{target} words).
6. Return ONLY the final edited text.

ORIGINAL SOURCE (fact reference only):
\"\"\"
{original_chunk}
\"\"\"

PASS 1 DRAFT TO REFINE:
\"\"\"
{pass_1_draft}
\"\"\"
"""


def build_repair_prompt(edited_content: str, banned_terms: list[str]) -> str:
    """QA-cleanup pass: rewrite ONLY the flagged sentences.

    Uses the user's cleanup template: the audit's flagged items are named,
    everything else must stay intact. Triggered by the deterministic
    banned-word audit in llm_service when the first rewrite fails it.
    """
    flagged = ", ".join(sorted(set(banned_terms)))
    return f"""The draft below triggered our automated QA audit for these specific items: {flagged}.

INSTRUCTIONS:
1. Rewrite ONLY the sentences containing those flagged words, em-dashes (—), or "not just X, but Y" contrast patterns using plain, everyday English.
2. Keep every surrounding sentence, fact, number, date, URL, heading, and total word count intact.
3. Return ONLY the corrected full text.

TEXT TO CLEAN:
\"\"\"
{edited_content}
\"\"\"

Return the corrected full text in edited_content. Set meta_title and meta_description to null, and in keyword_placements_summary write "Auto-fix pass: removed banned terms."
"""


def build_seo_metadata_prompt(req: HumanizeRequest, edited_text: str) -> str:
    """Dedicated Premium metadata call, using the user's template verbatim
    in structure. The excerpt is capped so the call stays fast and cheap."""
    excerpt = " ".join((edited_text or "").split()[:1200])
    return f"""Generate SEO metadata in strict JSON format for the edited {req.content_type} below.

BRIEF:
- Topic: {req.topic}
- Primary Keyword: {req.main_keyword}
- Secondary Keywords: {req.secondary_keywords}

STRICT CONSTRAINTS:
1. "metaTitle": Between 50 and 60 characters (including spaces). Must sound natural, include the primary keyword if provided, and avoid clickbait or banned AI words.
2. "metaDescription": Between 140 and 160 characters (including spaces). Clear, accurate summary inviting readers to click. No em-dashes or banned AI words.
3. "headingSuggestions": Array of 3 to 5 clear, scannable H2/H3 section headings matching the edited content.
4. Return ONLY valid JSON with keys: "metaTitle", "metaDescription", "headingSuggestions".

EDITED CONTENT:
\"\"\"
{excerpt}
\"\"\"
"""
