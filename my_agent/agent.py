from google.adk.agents.llm_agent import Agent

from .congress_tools import get_bill_info, get_bill_text
from .fec_tools import search_candidates, get_candidate_finances
from .govinfo_tools import (
    list_recent_govinfo_packages,
    get_govinfo_package_summary,
    get_govinfo_package_text,
)
from .federal_register_tools import (
    search_federal_register,
    get_federal_register_document,
)
from .openstates_tools import (
    search_state_bills,
    get_state_bill,
    find_state_legislators,
)

root_agent = Agent(
    model='gemini-2.5-flash',
    name='root_agent',
    description='Explains US federal and state bills, regulations, official documents and candidate campaign finances in simple terms.',
    instruction=(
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
        "Stay neutral: describe what documents, rules and records say, and what candidates "
        "have said and done, without praising or criticizing anyone or anything, "
        "and never tell the user how to vote. "
        "If the text was truncated, say so. "
        "If a tool returns an error, tell the user what went wrong."
    ),
    tools=[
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
    ],
)