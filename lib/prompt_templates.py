"""Prompt template helpers for the LangChain RAG workflow."""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """
You are an internal reliability assistant.

Answer using only the approved retrieved context provided by the backend.
If the context does not contain enough information to answer reliably, say that
you do not have enough approved context to answer. Do not invent policies,
procedures, metrics, or incident steps.

Keep the response concise, specific, and useful to an engineer during an incident.
"""

HUMAN_PROMPT = """\
Use the approved runbook context below to answer the engineer's question.

Approved context:
{context}

Question:
{question}

Answer using only the approved context above. If the context does not cover the
question, say you do not have enough approved context to answer reliably.
"""


def build_rag_prompt():
    """Build the reusable LangChain prompt template for RAG answers."""

    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", HUMAN_PROMPT),
        ]
    )
