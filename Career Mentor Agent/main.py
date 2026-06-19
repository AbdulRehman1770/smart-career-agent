from dotenv import load_dotenv
import os
from dataclasses import dataclass
from agents import (
    Agent, AsyncOpenAI, trace, asyncio,
    OpenAIChatCompletionsModel, RunConfig,
    Runner, function_tool, ModelSettings,
    RunContextWrapper
)
from faq_data import faq_list  # Sample: [("pricing", "We offer 3 plans...")]

# Load environment
load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not set in .env")

# Set up Gemini as OpenAI-compatible
external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)

config = RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=False
)

# Local User Context
@dataclass
class UserContext:
    username: str
    tone: str = "neutral"
    email: str | None = None

# Function Tool: FAQ Search
@function_tool
def faq_search(question: str, local_context: RunContextWrapper[UserContext]) -> str:
    question = question.lower()
    for keyword, answer in faq_list:
        if keyword in question:
            return answer
    return "Sorry, I couldn't find an answer. Would you like to talk to a human?"

# Dynamic Instructions
def context_aware(context: RunContextWrapper, agent: Agent) -> str:
    tone = getattr(context, "tone", "neutral")
    messages = getattr(context, "messages", [])
    if any("human" in msg.content.lower() for msg in messages):
        return "The user wants to talk to a human. Please respond politely and offer handoff."
    if tone == "frustrated":
        return "Be very empathetic and helpful. The user is upset."
    return "Answer politely and professionally."

# Base HelpDesk Agent
base_agent = Agent(
    name="HelpDeskAgent",
    instructions=context_aware,
    model_settings=ModelSettings(temperature=0.6),
    model=model
)

# Agent Clone (Friendly Tone)
friendly_agent = base_agent.clone(
    name="FriendlyAssistant",
    instructions="You are a very friendly and warm assistant."
)

# Streamed Response with Tracing
async def call_agent():
    user_context = UserContext(username="abdullah", tone="neutral")

    with trace("HelpDesk Workflow"):
        result = Runner.run_streamed(
            starting_agent=base_agent,
            input="Can I talk to a human agent?",
            context=user_context
        )

        async for event in result.stream_events():
            print(event)

# Run
asyncio.run(call_agent())
