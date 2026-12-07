"""Prompt builders for the Senior Human Editor role.

The system prompt encodes the editor brief: strict fact preservation,
the banned-cliche list, human rhythm, Grade 6-8 readability, and the
package-tier SEO rules. No facts are ever invented here or by the model.
"""
from __future__ import annotations

from analyzer import BANNED_PHRASES, BANNED_WORDS
from schemas import HumanizeRequest

HUMANIZER_SYSTEM_PROMPT = """
Rewrite the user's text in plain, straightforward English so it reads like a real person wrote it clearly and naturally.

Rules:
1. Keep every real fact, name, date, number, URL, and technical term accurate. Do not invent or remove information.
2. Never use em-dashes (—). Use normal periods and commas instead.
3. Do not use dramatic contrast patterns like "not just X, but Y" or "instead of X, Y".
4. Never use common AI words: delve, leverage, utilize, seamlessly, robust, comprehensive, transformative, cutting-edge, foster, empower, holistic, unlock, elevate, landscape, moreover, furthermore, additionally, featuring, enabling.
5. Use simple, ordinary verbs and natural phrasing. Do not try to sound clever, dramatic, promotional, or like a magazine writer.
6. Keep the original point of view, clean formatting, and correct grammar.

Output ONLY the rewritten text.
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
        "140-155 characters including the keyword and a clear call to action. "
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


def build_repair_prompt(edited_content: str, banned_terms: list[str]) -> str:
    """Targeted second pass: remove ONLY the banned terms that survived.

    Used by the auto-fix loop in llm_service when the deterministic
    banned-word audit fails on the first rewrite.
    """
    terms = ", ".join(sorted(set(banned_terms)))
    return f"""The edited text below still contains these banned AI-cliche words/phrases: {terms}

Rewrite ONLY the sentences that contain them, replacing each banned term with plain, natural English. Change nothing else: keep every fact, number, name, heading and the overall structure identical, and keep the word count within +/-3%.

Return the FULL corrected text in edited_content. Set meta_title and meta_description to null, and in keyword_placements_summary write "Auto-fix pass: removed banned terms."

TEXT:
\"\"\"
{edited_content}
\"\"\"
"""


def build_deep_humanize_prompt(edited_content: str) -> str:
    """DEEP HUMANIZE PASS — second, stronger rewrite for naturalness.

    Detectors flag predictable patterns: even sentence lengths, repeated
    sentence openings, formal transitions, low word variety. This pass
    attacks exactly those patterns while preserving every fact.
    """
    return f"""DEEP HUMANIZE PASS. The text below was already edited once, but it still reads like AI writing. Rewrite it again, stronger this time, so it reads like a real person wrote it.

Rules for this pass:
1. Sentence rhythm: mix very short sentences (3-6 words) with medium and long ones. Never let 3 sentences in a row have a similar length.
2. Never start two sentences in a row with the same word. Vary openings: a question, a short statement, a phrase like "In practice," or "For example,".
3. Use contractions where a real writer would (it's, don't, that's) in friendly/blog tones.
4. Replace predictable formal phrases with plain spoken equivalents. Cut filler openings like "It is worth noting" entirely.
4b. Never start 3 or more sentences or bullet points with the same word or pattern, and never use participle chains ("featuring X, enabling Y, transforming Z") — write direct active sentences.
5. Keep some natural imperfections of rhythm — real writing is not perfectly even — but keep grammar correct.
6. Preserve 100% of the facts, numbers, names, dates, headings and the main keyword placement. Keep the word count within +/-10%.
7. Never use any banned AI-cliche word from the system instructions.

Return the FULL rewritten text in edited_content. Set meta_title and meta_description to null, and in keyword_placements_summary write "Deep humanize pass applied."

TEXT:
\"\"\"
{edited_content}
\"\"\"
"""
