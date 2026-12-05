"""
Evaluation script with 8 test questions covering all SkyCity capabilities:
- 3 local RAG knowledge questions
- 2 live weather questions
- 2 live news questions
- 1 combined question (weather + news + local knowledge)

Runs non-interactively (tool approval disabled) and prints tools called,
retrieved sources, and the final answer for each question.
"""

from __future__ import annotations

import logging
from langchain_core.messages import ToolMessage

from Agents import build_agent, extract_text, extract_turn_rag_data

EVAL_QUESTIONS: list[tuple[str, str]] = [
    ("Knowledge 1", "What street food is Vadodara famous for, and where can I find it?"),
    ("Knowledge 2", "What are the must-visit landmarks in Mumbai and when is the best time to travel there?"),
    ("Knowledge 3", "What makes Gujarat unique for wildlife and cultural festivals?"),
    ("Weather 1", "What is the current weather in Delhi?"),
    ("Weather 2", "Should I carry an umbrella in Kolkata today?"),
    ("News 1", "What is the latest news in Gujarat?"),
    ("News 2", "What is the latest news in Mumbai?"),
    ("Combined 1", "Give me the current weather, latest news, and top places to visit in Vadodara."),
]


def main() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s [%(name)s] %(message)s",
    )

    agent = build_agent(require_approval=False)

    print(f"Running {len(EVAL_QUESTIONS)} SkyCity evaluation questions...\n")

    for idx, (category, question) in enumerate(EVAL_QUESTIONS, start=1):
        print("=" * 80)
        print(f"[{idx}/{len(EVAL_QUESTIONS)} | {category}] {question}")
        print("-" * 80)
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": question}]})
            messages = result["messages"]
            tools_used: list[str] = []
            for msg in messages:
                if isinstance(msg, ToolMessage) and msg.name and msg.name not in tools_used:
                    tools_used.append(msg.name)

            sources, _chunks = extract_turn_rag_data(messages)
            reply = extract_text(messages[-1].content)

            print(f"Tools called : {', '.join(tools_used) if tools_used else 'None'}")
            print(f"RAG sources  : {', '.join(sources) if sources else 'None'}")
            print(f"\nAnswer:\n{reply}\n")
        except Exception as exc:
            print(f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
