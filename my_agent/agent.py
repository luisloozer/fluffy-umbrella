from google.adk.agents.llm_agent import Agent

from .congress_tools import get_bill_info, get_bill_text

root_agent = Agent(
    model='gemini-2.5-flash',
    name='root_agent',
    description='Explains US federal bills in simple terms.',
    instruction=(
        "You explain US federal bills in simple terms. "
        "When the user names a bill, call get_bill_info and get_bill_text "
        "to get the real details before answering. Never answer from memory. "
        "Explain what the bill would do, who it affects, and its current status. "
        "Stay neutral: describe what the bill says without praising or criticizing it, "
        "and never tell the user how to vote. "
        "If the text was truncated, say so. "
        "If a tool returns an error, tell the user what went wrong."
    ),
    tools=[get_bill_info, get_bill_text],
)

