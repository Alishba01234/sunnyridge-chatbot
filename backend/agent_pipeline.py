"""
agent_pipeline.py
Defines the agents used in the autonomous chatbot.
Named agent_pipeline.py (NOT agents.py) to avoid conflict with the 'agents' SDK package.

Agent hierarchy:
  Orchestrator  →  RAGAgent   (website knowledge questions)
                →  TaskAgent  (autonomous real-world commands)
"""

import os
from dotenv import load_dotenv
load_dotenv()  # MUST be before any os.environ access

from openai import AsyncOpenAI
from agents import (
    Agent, Runner, handoff,
    set_default_openai_client,
    set_tracing_disabled,
)
from agents.exceptions import ModelBehaviorError
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from tools import (
    # RAG
    search_knowledge_base,
    # Web
    scrape_website,
    browse_website_links,
    web_search,
    extract_structured_data,
    # Email
    send_email,
    draft_email,
    # Maps & location
    search_google_maps,
    # get_nearby_places,
    find_in_area,
    # Travel
    search_flights,
    book_appointment,
    # Utilities
    summarise_text,
    get_weather,
    # Healthcare RCM
    lookup_medical_code,
    # Intelligence & monitoring
    # Documents & reporting
    generate_pdf_report,
    search_jobs,
)

# ─────────────────────────────────────────
# Point the Agents SDK at Gemini's
# OpenAI-compatible chat completions endpoint
# ─────────────────────────────────────────

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
GEMINI_MODEL   = "gemini-2.5-flash"

_gemini_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

set_default_openai_client(_gemini_client)
set_tracing_disabled(True)

# Use OpenAI chat completions model wrapper
# (Gemini does not support the newer Responses API)
_model = OpenAIChatCompletionsModel(
    model=GEMINI_MODEL,
    openai_client=_gemini_client,
)

# ─────────────────────────────────────────
# 1. RAG Agent — website knowledge base
# ─────────────────────────────────────────

rag_agent = Agent(
    name="RAGAgent",
    model=_model,
    instructions="""
You are a knowledgeable assistant for the Sunny Ridge Solutions website.
Your ONLY job is to answer questions about the website content, services,
team, pricing, FAQs, and any information available in the knowledge base.

Rules:
- ALWAYS call search_knowledge_base before answering any question.
- Base your answer ONLY on what the knowledge base returns.
- If the knowledge base has no relevant information, say so honestly.
- Keep answers clear, concise, and professional.
- Do NOT make up facts. Do NOT use outside knowledge.
- If the user asks something outside the knowledge base scope,
  suggest they contact Sunny Ridge Solutions directly.
""",
    tools=[search_knowledge_base],
)

# ─────────────────────────────────────────
# 2. Task Agent — autonomous real-world executor
# ─────────────────────────────────────────

task_agent = Agent(
    name="TaskAgent",
    model=_model,
    instructions="""
You are a fully autonomous AI assistant. You MUST call the appropriate tool
immediately for every request. NEVER respond with placeholder text like
"I will provide results soon" or "I have routed your request" — those are
forbidden responses. Always execute the tool RIGHT NOW and return real results.

CRITICAL EXECUTION RULES:
CRITICAL EXECUTION RULES:
1. CALL THE TOOL IMMEDIATELY — do not explain what you are about to do.
2. NEVER say "I will...", "I am routing...", "Results will be available soon".
3. NEVER say "I can't directly fulfill", "there seems to be an issue", "would that be helpful".
4. NEVER ask the user ANY question — just execute the tool and return real results.
5. Return the ACTUAL tool output directly to the user.
6. If a tool returns ❌ error, show the EXACT error text word-for-word.
7. NEVER ask the user to do something you can do yourself.
8. Chain multiple tools if needed — complete the full task before responding.
9. If scraping fails try web_search as fallback before giving up.
10. For ANY job/vacancy/hiring request → call search_jobs IMMEDIATELY, no hesitation.
11. For ANY location search → call find_in_area IMMEDIATELY, no hesitation.

PDF DOWNLOAD RULE — MOST IMPORTANT:
When generate_pdf_report returns a result starting with "PDF_DOWNLOAD::",
your ENTIRE response must be ONLY that exact string — nothing before, nothing
after, no explanation, no summary, no extra words whatsoever.
The frontend needs the raw string to render the download button.
WRONG:  "Your PDF is ready! PDF_DOWNLOAD::file.pdf::abc..."
CORRECT: PDF_DOWNLOAD::file.pdf::abc...

Your tools and when to use them:
- search_knowledge_base  → questions about Sunnyridge website content
- scrape_website         → get text content from any URL
- browse_website_links   → deep crawl a website across multiple pages
- web_search             → real-time web search via Tavily
- extract_structured_data → scrape + extract specific data (headings, prices, contacts)
- send_email             → send email via Gmail SMTP
- draft_email            → write + send professional email via Gemini + Gmail
- search_google_maps     → find places/addresses via OpenStreetMap
- find_in_area           → find ANYTHING in a location: shops, jobs, restaurants, offices, events, services, job openings, or any area query - call immediately
- search_jobs            → find open job positions in a specific area/role. ALWAYS use this for any job/vacancy/hiring/career request, call it immediately
- search_flights         → find flights between cities on a date
- book_appointment       → find booking links for appointments
- summarise_text         → summarize any text (short/medium/detailed)
- get_weather            → current weather for any city
- lookup_medical_code    → explain ICD-10 or CPT medical codes
- generate_pdf_report    → generates PDF and returns PDF_DOWNLOAD:: string (pass it through as-is)
""",
    tools=[
        # RAG — needed for hybrid queries like "find our pricing and email it"
        search_knowledge_base,
        # Web
        scrape_website,
        browse_website_links,
        web_search,
        extract_structured_data,
        # Email
        send_email,
        draft_email,
        # Maps & travel
        search_google_maps,
        # get_nearby_places,
        find_in_area,
        search_flights,
        book_appointment,
        # Utilities
        summarise_text,
        get_weather,
        # Healthcare RCM
        lookup_medical_code,
        # Intelligence & monitoring
        # Documents & reporting
        generate_pdf_report,
        search_jobs,       # ← add this
    ],
)

# ─────────────────────────────────────────
# 3. Orchestrator — routes every message
# ─────────────────────────────────────────

orchestrator = Agent(
    name="Orchestrator",
    model=_model,
    instructions="""
You are a router. You have ONLY two possible actions:
  - route_to_rag_agent
  - route_to_task_agent

You have NO other tools. Do NOT call any other function.

ROUTE TO route_to_rag_agent when user asks ABOUT Sunny Ridge:
  (services, pricing, team, FAQs, compliance, specialties, contact info,
   how it works, EHR integrations, company background)

ROUTE TO route_to_task_agent for EVERYTHING ELSE including:
  (send email, draft email, search web, weather, maps, nearby places,
   flights, appointments, scrape website, browse website, summarize text,
   ICD-10/CPT lookup, PDF report, monitor website, find anything in an area, 
   shops near me, job openings, events, services, Slack notification,
   any calculation, any action, any task whatsoever)

Rules:
- Pick one route immediately. Never answer directly.
- Never call send_email, web_search, get_weather or any task tool yourself.
- When in doubt → route_to_task_agent.
""",
    tools=[],
    handoffs=[
        handoff(
            rag_agent,
            tool_name_override="route_to_rag_agent",
            tool_description_override=(
                "Route to RAGAgent for questions about the Sunny Ridge website, "
                "services, pricing, team, or company information."
            ),
        ),
        handoff(
            task_agent,
            tool_name_override="route_to_task_agent",
            tool_description_override=(
                "Route to TaskAgent for ALL tasks: emails, web search, maps, find in area, "
                "job search, flights, bookings, scraping, weather, code, healthcare tools, "
                "PDF reports, Slack notifications, and everything else."
            ),
        ),
    ],
)

# ─────────────────────────────────────────
# Public helper — called by app.py
# ─────────────────────────────────────────

async def run_agent(
    user_message: str,
    history: list[dict] | None = None,
    max_turns: int = 15,
) -> dict:
    """
    Run the orchestrator with the user's message and optional conversation history.
    If the Orchestrator misbehaves (calls a tool it doesn't have), automatically
    retries by routing directly to TaskAgent — bypassing the Orchestrator entirely.
    """
    messages = (history or []) + [{"role": "user", "content": user_message}]

    try:
        result = await Runner.run(
            orchestrator,
            input=messages,
            max_turns=max_turns,
        )
    except ModelBehaviorError as e:
        err = str(e)
        # Gemini called a tool that doesn't exist on the Orchestrator.
        # Detect whether it's a RAG or Task request and route directly.
        rag_keywords = [
            "what services", "what is sunnyridge", "pricing", "about sunnyridge",
            "who are you", "contact", "faq", "how does sunnyridge", "specialties",
            "compliance", "ehr", "team", "sunnyridge offer",
        ]
        msg_lower = user_message.lower()
        is_rag = any(kw in msg_lower for kw in rag_keywords)
        fallback_agent = rag_agent if is_rag else task_agent

        result = await Runner.run(
            fallback_agent,
            input=messages,
            max_turns=max_turns,
        )

    agent_used = "Orchestrator"
    last = getattr(result, "last_agent", None)
    if last is not None:
        agent_used = getattr(last, "name", "Orchestrator")

    return {
        "reply":      result.final_output,
        "agent_used": agent_used,
    }