"""Hello Agent - minimal tool-using bot (Day 1 H4)."""

from __future__ import annotations

import os

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool

DEFAULT_MODEL = "bedrock_converse:openai.gpt-oss-120b-1:0"


@tool
def get_weather(city: str) -> str:
    """Return the current weather for a city. Use this when the user asks about weather."""
    return f"It's 28C and sunny in {city}."


@tool
def search_news(topic: str) -> str:
    """Search for the latest news on a topic. Use this when the user asks for news or headlines."""
    return f"Top story on {topic}: AI agents are eating tools."


TOOLS: list[BaseTool] = [get_weather, search_news]
TOOLS_BY_NAME: dict[str, BaseTool] = {t.name: t for t in TOOLS}

model = init_chat_model(os.getenv("MONK_MODEL", DEFAULT_MODEL)).bind_tools(TOOLS)


def agent_run(question: str) -> str:
    messages: list[BaseMessage] = [HumanMessage(content=question)]
    for _ in range(6):
        ai_msg = model.invoke(messages)
        messages.append(ai_msg)
        if not ai_msg.tool_calls:
            content = ai_msg.content
            return content if isinstance(content, str) else str(content)
        for tc in ai_msg.tool_calls:
            result = TOOLS_BY_NAME[tc["name"]].invoke(tc["args"])
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
    raise RuntimeError("Agent exceeded maximum tool-call iterations")


if __name__ == "__main__":
    answer = agent_run("What is the weather in Bangalore today and what's the latest AI news?")
    print(answer)
