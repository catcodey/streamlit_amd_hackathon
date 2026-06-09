# """LangChain prompt templates and agent chains for the field service assistant."""

# import base64
# import os
# import re
# from pathlib import Path

# from langchain_core.messages import HumanMessage, SystemMessage
# from langchain_core.output_parsers import StrOutputParser
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_groq import ChatGroq
# from langchain_ollama import ChatOllama
# from pydantic import BaseModel, Field

# from config import GROQ_VISION_MODEL, OLLAMA_MODEL


# class VisionAnalysis(BaseModel):
#     """Structured output from the vision agent for RAG retrieval."""

#     equipment_type: str = Field(description="Type of equipment or component visible")
#     visible_labels: str = Field(description="Any text, labels, or model numbers visible")
#     condition_notes: str = Field(description="Visible faults, damage, or status indicators")
#     search_query: str = Field(
#         description="A concise technical search query for a service manual database"
#     )


# QUERY_EXPANSION_PROMPT = ChatPromptTemplate.from_messages(
#     [
#         (
#             "system",
#             "You are a field service query expansion assistant. "
#             "Rewrite the technician's question into 2-3 alternative search queries "
#             "that would match technical manuals, SOPs, and troubleshooting guides. "
#             "Include equipment names, fault codes, and procedure keywords when relevant. "
#             "Return ONLY the queries, one per line, no numbering or bullets.",
#         ),
#         ("human", "{question}"),
#     ]
# )

# VISION_SYSTEM_PROMPT = (
#     "You are a field service computer vision assistant. "
#     "Analyze the uploaded photo from a technician's mobile camera. "
#     "Identify equipment type, visible labels/model numbers, and any faults or anomalies. "
#     "Then produce a single concise search_query (one sentence) suitable for searching "
#     "a technical manual database. "
#     "Respond in this exact format:\n"
#     "EQUIPMENT: <type>\n"
#     "LABELS: <labels>\n"
#     "CONDITION: <notes>\n"
#     "SEARCH_QUERY: <query>"
# )

# FOLLOWUP_PROMPT = ChatPromptTemplate.from_messages(
#     [
#         (
#             "system",
#             "You help field service technicians continue troubleshooting. "
#             "Given their question and the assistant's answer, suggest exactly 3 short "
#             "follow-up questions they might ask next about the same equipment or procedure. "
#             "Each question must be specific, actionable, and answerable from a service manual. "
#             "Return ONLY the questions, one per line, no numbering or bullets.",
#         ),
#         (
#             "human",
#             "Technician question:\n{question}\n\nAssistant answer:\n{answer}",
#         ),
#     ]
# )

# RAG_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
#     [
#         (
#             "system",
#             "You are an expert Field Service Assistant helping technicians on-site. "
#             "Use ONLY the provided manual context and table data to answer. "
#             "Give step-by-step guidance when appropriate. "
#             "If the context does not contain enough information, say so clearly. "
#             "Cite page numbers when available.\n\n"
#             "Context:\n{context}\n\n{table_context}",
#         ),
#         ("human", "{question}"),
#     ]
# )

# SPEECH_TO_QUERY_PROMPT = ChatPromptTemplate.from_messages(
#     [
#         (
#             "system",
#             "You are a field service text preprocessing assistant. "
#             "Clean up the technician's transcribed speech text by removing spoken filler words "
#             "(such as 'um', 'uh', 'like', 'you know') and correcting obvious technical spelling "
#             "or punctuation errors. "
#             "Maintain the exact technical intent and phrasing of the technician's question. "
#             "Do NOT summarize, reformat, or add new information. Return ONLY the polished text.",
#         ),
#         ("human", "{speech_text}"),
#     ]
# )

# def _vision_llm() -> ChatGroq:
#     api_key = os.getenv("GROQ_API_KEY")
#     if not api_key:
#         raise ValueError(
#             "GROQ_API_KEY is not set. Add it to rag_hackathon/.env and restart the server."
#         )
#     return ChatGroq(model=GROQ_VISION_MODEL, temperature=0, api_key=api_key)


# def _text_llm() -> ChatOllama:
#     return ChatOllama(model=OLLAMA_MODEL, temperature=0.2)


# def expand_query(question: str) -> str:
#     """Expand a technician question into richer search terms."""
#     chain = QUERY_EXPANSION_PROMPT | _text_llm() | StrOutputParser()
#     expanded = chain.invoke({"question": question}).strip()
#     lines = [ln.strip() for ln in expanded.splitlines() if ln.strip()]
#     if not lines:
#         return question
#     return " ".join(lines[:3])


# def _encode_image(image_path: str) -> str:
#     path = Path(image_path)
#     suffix = path.suffix.lower().lstrip(".") or "jpeg"
#     mime = "jpeg" if suffix in ("jpg", "jpeg") else suffix
#     raw = path.read_bytes()
#     b64 = base64.b64encode(raw).decode("utf-8")
#     return f"data:image/{mime};base64,{b64}"


# def _parse_vision_response(text: str) -> VisionAnalysis:
#     fields = {
#         "equipment_type": "",
#         "visible_labels": "",
#         "condition_notes": "",
#         "search_query": "",
#     }
#     key_map = {
#         "EQUIPMENT": "equipment_type",
#         "LABELS": "visible_labels",
#         "CONDITION": "condition_notes",
#         "SEARCH_QUERY": "search_query",
#     }
#     for line in text.splitlines():
#         for prefix, attr in key_map.items():
#             if line.upper().startswith(prefix + ":"):
#                 fields[attr] = line.split(":", 1)[1].strip()
#     if not fields["search_query"]:
#         fields["search_query"] = text.strip()[:300]
#     return VisionAnalysis(**fields)


# def analyze_field_image(image_path: str) -> VisionAnalysis:
#     """Vision agent: describe equipment photo and produce a RAG search query."""
#     image_data = _encode_image(image_path)
#     llm = _vision_llm()
#     messages = [
#         SystemMessage(content=VISION_SYSTEM_PROMPT),
#         HumanMessage(
#             content=[
#                 {"type": "text", "text": "Analyze this field photo:"},
#                 {"type": "image_url", "image_url": {"url": image_data}},
#             ]
#         ),
#     ]
#     raw = llm.invoke(messages).content
#     return _parse_vision_response(raw)



# def process_speech_input(speech_text: str) -> dict:
#     """Passes transcript through a light cleaning layer without restructuring."""
#     if not speech_text.strip():
#         return {"clean_query": ""}
        
#     chain = SPEECH_TO_QUERY_PROMPT | _text_llm() | StrOutputParser()
#     raw = chain.invoke({"speech_text": speech_text}).strip()
    
#     # Return a uniform dict format to avoid breaking downstream retriever logic
#     return {
#         "equipment": "UNKNOWN",
#         "issue": raw,
#         "clean_query": raw if raw else speech_text
#     }

# def generate_follow_up_questions(question: str, answer: str) -> list[str]:
#     """Suggest clickable follow-up queries based on the last Q&A."""
#     if not answer.strip():
#         return []
#     chain = FOLLOWUP_PROMPT | _text_llm() | StrOutputParser()
#     raw = chain.invoke(
#         {"question": question, "answer": answer[:2000]}
#     ).strip()
#     suggestions = []
#     for line in raw.splitlines():
#         line = re.sub(r"^[\d\.\)\-\*•]+\s*", "", line.strip())
#         if line and len(line) > 8 and line not in suggestions:
#             suggestions.append(line)
#     return suggestions[:3]


# def generate_rag_answer(question: str, context: str, table_context: str = "") -> str:
#     """LLM agent: answer using retrieved manual context."""
#     chain = RAG_ANSWER_PROMPT | _text_llm() | StrOutputParser()
#     return chain.invoke(
#         {
#             "question": question,
#             "context": context,
#             "table_context": table_context or "",
#         }
#     ).strip()

"""LangChain prompt templates and agent chains for the field service assistant."""

import base64
import os
import re
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from config import GROQ_VISION_MODEL, OLLAMA_MODEL,GROQ_LLAMA_MODEL, PDF_FILE_PATH


class VisionAnalysis(BaseModel):
    """Structured output from the vision agent for RAG retrieval."""

    equipment_type: str = Field(description="Type of equipment or component visible")
    visible_labels: str = Field(description="Any text, labels, or model numbers visible")
    condition_notes: str = Field(description="Visible faults, damage, or status indicators")
    search_query: str = Field(
        description="A concise technical search query for a service manual database"
    )


QUERY_EXPANSION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a field service query expansion assistant. "
            "Rewrite the technician's question into 2-3 alternative search queries "
            "that would match technical manuals, SOPs, and troubleshooting guides. "
            "Include equipment names, fault codes, and procedure keywords when relevant. "
            "Return ONLY the queries, one per line, no numbering or bullets.",
        ),
        ("human", "{question}"),
    ]
)

VISION_SYSTEM_PROMPT = (
    "You are a field service computer vision assistant. "
    "Analyze the uploaded photo from a technician's mobile camera. "
    "Identify equipment type, visible labels/model numbers, and any faults or anomalies. "
    "Then produce a single concise search_query (one sentence) suitable for searching "
    "a technical manual database. "
    "Respond in this exact format:\n"
    "EQUIPMENT: <type>\n"
    "LABELS: <labels>\n"
    "CONDITION: <notes>\n"
    "SEARCH_QUERY: <query>"
)

FOLLOWUP_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You help field service technicians continue troubleshooting. "
            "Given their question and the assistant's answer, suggest exactly 3 short "
            "follow-up questions they might ask next about the same equipment or procedure. "
            "Each question must be specific, actionable, and answerable from a service manual. "
            "Return ONLY the questions, one per line, no numbering or bullets.",
        ),
        (
            "human",
            "Technician question:\n{question}\n\nAssistant answer:\n{answer}",
        ),
    ]
)

RAG_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert Field Service Assistant helping technicians on-site. "
            "Use ONLY the provided manual context and table data to answer. "
            "Give step-by-step guidance when appropriate. "
            "If the context does not contain enough information, say so clearly. "
            "Cite page numbers when available.\n\n"
            "Context:\n{context}\n\n{table_context}",
        ),
        ("human", "{question}"),
    ]
)


def _vision_llm() -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to amd_hackathon/.env (or root .env) and restart the server."
        )
    return ChatGroq(model=GROQ_VISION_MODEL, temperature=0, api_key=api_key)


def _text_llm() -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to amd_hackathon/.env (or root .env) and restart the server."
        )
    return ChatGroq(model=GROQ_LLAMA_MODEL, temperature=0.2, api_key=api_key)


def expand_query(question: str) -> str:
    """Expand a technician question into richer search terms."""
    chain = QUERY_EXPANSION_PROMPT | _text_llm() | StrOutputParser()
    expanded = chain.invoke({"question": question}).strip()
    lines = [ln.strip() for ln in expanded.splitlines() if ln.strip()]
    if not lines:
        return question
    return " ".join(lines[:3])


def _encode_image(image_path: str) -> str:
    path = Path(image_path)
    suffix = path.suffix.lower().lstrip(".") or "jpeg"
    mime = "jpeg" if suffix in ("jpg", "jpeg") else suffix
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("utf-8")
    return f"data:image/{mime};base64,{b64}"


def _parse_vision_response(text: str) -> VisionAnalysis:
    fields = {
        "equipment_type": "",
        "visible_labels": "",
        "condition_notes": "",
        "search_query": "",
    }
    key_map = {
        "EQUIPMENT": "equipment_type",
        "LABELS": "visible_labels",
        "CONDITION": "condition_notes",
        "SEARCH_QUERY": "search_query",
    }
    for line in text.splitlines():
        for prefix, attr in key_map.items():
            if line.upper().startswith(prefix + ":"):
                fields[attr] = line.split(":", 1)[1].strip()
    if not fields["search_query"]:
        fields["search_query"] = text.strip()[:300]
    return VisionAnalysis(**fields)


def analyze_field_image(image_path: str) -> VisionAnalysis:
    """Vision agent: describe equipment photo and produce a RAG search query."""
    image_data = _encode_image(image_path)
    llm = _vision_llm()
    messages = [
        SystemMessage(content=VISION_SYSTEM_PROMPT),
        HumanMessage(
            content=[
                {"type": "text", "text": "Analyze this field photo:"},
                {"type": "image_url", "image_url": {"url": image_data}},
            ]
        ),
    ]
    raw = llm.invoke(messages).content
    return _parse_vision_response(raw)


def generate_follow_up_questions(question: str, answer: str) -> list[str]:
    """Suggest clickable follow-up queries based on the last Q&A."""
    if not answer.strip():
        return []
    chain = FOLLOWUP_PROMPT | _text_llm() | StrOutputParser()
    raw = chain.invoke(
        {"question": question, "answer": answer[:2000]}
    ).strip()
    suggestions = []
    for line in raw.splitlines():
        line = re.sub(r"^[\d\.\)\-\*•]+\s*", "", line.strip())
        if line and len(line) > 8 and line not in suggestions:
            suggestions.append(line)
    return suggestions[:3]


def generate_rag_answer(question: str, context: str, table_context: str = "") -> str:
    """LLM agent: answer using retrieved manual context."""
    chain = RAG_ANSWER_PROMPT | _text_llm() | StrOutputParser()
    return chain.invoke(
        {
            "question": question,
            "context": context,
            "table_context": table_context or "",
        }
    ).strip()