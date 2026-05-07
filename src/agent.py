from langchain_openai import ChatOpenAI
from src.tools import pdf_search, pdf_summary
from src.logger import logger


def decide_tool(question: str):
    question_lower = question.lower()

    if "summary" in question_lower or "summarize" in question_lower:
        return "summary"

    return "search"


def run_agent(question: str):
    logger.info(f"Agent received question: {question}")

    tool_type = decide_tool(question)

    logger.info(f"Agent selected tool: {tool_type}")

    if tool_type == "summary":
        tool_output = pdf_summary(question)
    else:
        tool_output = pdf_search(question)

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    prompt = f"""
You are a strict PDF assistant.

Rules:
1. Answer ONLY using the provided content.
2. Do NOT use outside knowledge.
3. Do NOT hallucinate.
4. If answer not found, say:
"I could not find the answer in the uploaded PDF."

Content:
{tool_output}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)

    return response.content