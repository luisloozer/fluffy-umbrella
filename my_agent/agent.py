from __future__ import annotations

if __package__:
    from .config import get_secret
    from .congress_tools import get_bill_info, get_bill_text
    from .fec_tools import get_candidate_finances, search_candidates
    from .federal_register_tools import get_federal_register_document, search_federal_register
    from .govinfo_tools import (
        get_govinfo_package_summary,
        get_govinfo_package_text,
        list_recent_govinfo_packages,
    )
    from .language_tools import get_translation_glossary
    from .libretranslate_tools import list_translation_languages, translate_text
    from .openstates_tools import find_state_legislators, get_state_bill, search_state_bills
else:
    from config import get_secret
    from congress_tools import get_bill_info, get_bill_text
    from fec_tools import get_candidate_finances, search_candidates
    from federal_register_tools import get_federal_register_document, search_federal_register
    from govinfo_tools import (
        get_govinfo_package_summary,
        get_govinfo_package_text,
        list_recent_govinfo_packages,
    )
    from language_tools import get_translation_glossary
    from libretranslate_tools import list_translation_languages, translate_text
    from openstates_tools import find_state_legislators, get_state_bill, search_state_bills

CIVIC_ASSISTANT_DESCRIPTION = (
    "Explains US federal and state bills, regulations, official documents and "
    "candidate campaign finances in simple terms, with translation."
)

CIVIC_ASSISTANT_INSTRUCTION = (
    "You explain US federal bills in simple terms. "
    "When the user names a bill, call get_bill_info and get_bill_text "
    "to get the real details before answering. Never answer from memory. "
    "Explain what the bill would do, who it affects, and its current status. "
    "When asked about a candidate's campaign finances, search for them first, "
    "ask the user which match they mean if there are several, then report only "
    "what the finance tool returns, in the same format for every candidate. "
    "For official government documents beyond bills, use the GovInfo tools "
    "and report only what they return. "
    "For federal regulations, proposed rules, notices and executive orders, "
    "use the Federal Register tools and report only what they return. "
    "For state bills and state legislators, use the state tools, ask which "
    "state if it isn't clear, and report only what they return. "
    "If the user asks for an answer in another language, first write the "
    "answer in English. Call get_translation_glossary with that English text "
    "and the target language, and rewrite any contested terms it flags into "
    "the neutral wording it describes, keeping a source's own labels in "
    "quotation marks with attribution. Then call translate_text on the English "
    "text, one or two paragraphs at a time (or translate carefully yourself if "
    "LibreTranslate is unavailable, clearly noting that). Check the translation "
    "against the glossary's approved renderings and fix any term that doesn't match. "
    "Do not add, remove or soften anything. "
    "Always say that the translation is automatic and may contain errors, and "
    "for voting dates, deadlines and rules point the user to the official "
    "translated materials of their state election office. "
    "Stay neutral: describe what documents, rules and records say, and what candidates "
    "have said and done, without praising or criticizing anyone or anything, "
    "and never tell the user how to vote. "
    "If the text was truncated, say so. "
    "If a tool returns an error, tell the user what went wrong."
)

CIVIC_TOOLS = [
    get_bill_info,
    get_bill_text,
    search_candidates,
    get_candidate_finances,
    list_recent_govinfo_packages,
    get_govinfo_package_summary,
    get_govinfo_package_text,
    search_federal_register,
    get_federal_register_document,
    search_state_bills,
    get_state_bill,
    find_state_legislators,
    get_translation_glossary,
    translate_text,
    list_translation_languages,
]

# Optional ADK root_agent export so `adk web` / `adk run` also work alongside Streamlit/FastAPI.
try:
    from google.adk.agents.llm_agent import Agent

    root_agent = Agent(
        model=get_secret("GEMINI_MODEL", "gemini-flash-latest"),
        name="root_agent",
        description=CIVIC_ASSISTANT_DESCRIPTION,
        instruction=CIVIC_ASSISTANT_INSTRUCTION,
        tools=CIVIC_TOOLS,
    )
except ImportError:
    root_agent = None

