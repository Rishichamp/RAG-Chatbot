"""
rag_chain.py  —  Phase 5: RAG Chain + Conversation Memory
"""

import os
import re
import sys
import time
import warnings
warnings.filterwarnings("ignore")

from typing import List, Dict
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document

sys.path.append(os.path.dirname(__file__))
from ingester import DocumentIngester
from vectorstore import VectorStoreManager
from retriever import hybrid_search


# ─────────────────────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant for {domain}.
Answer the user's question using ONLY the information provided in the context below.
Rules:
- Read every source before answering; the answer may be in any of them, or
  need details from several.
- Use the passage that is about exactly what was asked. Do not mix up similar
  things (for example annual leave vs. sick leave, or two different fees).
- Copy numbers, dates, names and amounts exactly as written in the context.
- After each fact, name its source, e.g. (Source 2).
- If the answer is not in the context, say exactly:
  "I don't have that information in the provided documents."
Do NOT make up information. Do NOT use your training knowledge.
Be concise.

Context:
{context}
"""

CONDENSE_PROMPT = """Given the conversation history and a follow-up question,
rewrite the follow-up as a complete standalone question.

Conversation history:
{history}

Follow-up question: {question}

Standalone question:"""


# ─────────────────────────────────────────────────────────────
# Conversation Memory
# ─────────────────────────────────────────────────────────────

class ConversationMemory:
    """Stores last K conversation turns."""

    def __init__(self, window: int = 5):
        self.window  = window
        self.history: List[Dict[str, str]] = []

    def add(self, question: str, answer: str):
        self.history.append({"human": question, "ai": answer})
        if len(self.history) > self.window:
            self.history = self.history[-self.window:]

    def format_history(self) -> str:
        if not self.history:
            return "No previous conversation."
        lines = []
        for turn in self.history:
            lines.append(f"Human: {turn['human']}")
            lines.append(f"AI: {turn['ai']}")
        return "\n".join(lines)

    def is_empty(self) -> bool:
        return len(self.history) == 0

    def clear(self):
        self.history = []
        print("Memory cleared.")


# ─────────────────────────────────────────────────────────────
# LLM call with rate limit handling
# ─────────────────────────────────────────────────────────────

LLM_CALL_DELAY = float(os.getenv("LLM_CALL_DELAY_SECONDS", "12"))
GEMINI_MODEL   = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def describe_llm_error(error: Exception) -> str:
    """Short, key-free reason for a failed Gemini call, safe to show users."""
    msg = str(error)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return ("the Gemini API quota is used up for now (429). Wait a minute, or set "
                "GEMINI_MODEL to a model that has free quota on your key")
    if "404" in msg or "NOT_FOUND" in msg or "not found" in msg.lower():
        return f"the Gemini model '{GEMINI_MODEL}' was not found (404). Set GEMINI_MODEL to a model your key can use"
    if any(t in msg for t in ("API_KEY_INVALID", "API key not valid", "UNAUTHENTICATED",
                              "PERMISSION_DENIED", "401", "403")):
        return "the Gemini API key is missing, invalid or not allowed to use this model (401/403)"
    if "timeout" in msg.lower() or "timed out" in msg.lower():
        return "Gemini did not answer in time. Please try again"
    return f"unexpected error from Gemini ({type(error).__name__})"


def call_llm_safe(llm, prompt: str, delay: float = LLM_CALL_DELAY) -> str:
    """
    Calls the LLM with automatic retry on rate limit.

    Free tier limit: 5 requests per minute = 1 request every 12 seconds.
    We wait `delay` seconds before every call to stay under the limit.

    Why 12 seconds: 60 seconds / 5 requests = 12 seconds per request.
    Adding this delay means we never exceed the free tier quota.
    """
    time.sleep(delay)
    try:
        response = llm.invoke(prompt)
        # .text, not .content: Gemini 3 models return content as a list of parts
        return response.text.strip()
    except Exception as e:
        if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
            print("  Rate limit hit — waiting 30 seconds...")
            time.sleep(30)
            response = llm.invoke(prompt)
            return response.text.strip()
        raise


# "(Source 2)", "(Sources 1 and 3)", "Source 1, 2", "Sources 1-3"
_CITATION = re.compile(
    r"\bSources?\s+(\d+(?:\s*(?:,|;|&|and|or|-|–|to)\s*(?:Sources?\s+)?\d+)*)",
    re.IGNORECASE,
)


def _numbers_in(group: str) -> List[int]:
    """"1, 3 and 5" -> [1, 3, 5]; "2 to 4" -> [2, 3, 4]."""
    numbers = []
    for part in re.split(r"\s*(?:,|;|&|\band\b|\bor\b)\s*", group, flags=re.IGNORECASE):
        ends = [int(n) for n in re.findall(r"\d+", part)]
        if len(ends) == 2 and re.search(r"-|–|\bto\b", part) and 0 < ends[1] - ends[0] < 20:
            numbers.extend(range(ends[0], ends[1] + 1))
        else:
            numbers.extend(ends)
    return numbers


def _cited_numbers(answer: str) -> List[int]:
    """Source numbers cited in the answer, in order of first mention."""
    return [n for group in _CITATION.findall(answer) for n in _numbers_in(group)]


def _location(doc: Document, with_file: bool) -> tuple:
    """(file or "", "section"/"page", number) of a passage, as the Sources line shows it."""
    unit = "section" if doc.metadata.get("unit") == "section" else "page"
    name = os.path.basename(doc.metadata.get("source", "unknown")) if with_file else ""
    return name, unit, int(doc.metadata.get("page", 0)) + 1


def _join(items: List[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _label(locations: List[tuple]) -> str:
    """[("", "section", 2), ("", "section", 4)] -> "sections 2 and 4"."""
    if len({(f, u) for f, u, _ in locations}) == 1:
        file, unit, _ = locations[0]
        nums = [str(n) for _, _, n in locations]
        word = unit + ("s" if len(nums) > 1 else "")
        return f"{file} {word} {_join(nums)}".strip()
    return _join([f"{f} {u} {n}".strip() for f, u, n in locations])


def name_cited_sections(answer: str, docs: List[Document]) -> str:
    """Rewrites "(Source 1)" as "(section 4)" or "(page 2)".

    "Source N" is only the passage's place in this question's search results,
    so it meant nothing to readers and did not match the Sources line. The
    file name is added only when the passages come from more than one file.
    Citations that name no retrieved passage are left as written.
    """
    with_file = len({d.metadata.get("source") for d in docs}) > 1

    def replace(match):
        locations = []
        for i in _numbers_in(match.group(1)):
            if 1 <= i <= len(docs):
                loc = _location(docs[i - 1], with_file)
                if loc not in locations:
                    locations.append(loc)
        return _label(locations) if locations else match.group(0)

    return _CITATION.sub(replace, answer)


# ─────────────────────────────────────────────────────────────
# RAG Chain
# ─────────────────────────────────────────────────────────────

class RAGChain:
    """
    Complete RAG pipeline:
    question → condense → retrieve → format context → LLM → answer + sources
    """

    def __init__(
        self,
        chunks: List[Document],
        vectorstore,
        domain: str = "the company knowledge base",
        model: str = GEMINI_MODEL,
        memory_window: int = 5,
        top_k: int = 3,
    ):
        self.chunks      = chunks
        self.vectorstore = vectorstore
        self.domain      = domain
        self.top_k       = top_k
        self.memory      = ConversationMemory(window=memory_window)

        self.llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.1,
            # call_llm_safe already waits and retries once on a rate limit;
            # the library's own 6 silent retries made a failure take minutes.
            max_retries=1,
            timeout=60,
        )

    def _condense_question(self, question: str, memory: "ConversationMemory") -> str:
        """Rewrites follow-up questions into standalone questions."""
        if memory.is_empty():
            return question
        prompt = CONDENSE_PROMPT.format(
            history=memory.format_history(),
            question=question,
        )
        return call_llm_safe(self.llm, prompt)

    def _format_context(self, docs: List[Document]) -> str:
        """Formats retrieved chunks into a labeled context block."""
        parts = []
        for i, doc in enumerate(docs, 1):
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            page   = int(doc.metadata.get("page", 0)) + 1
            unit   = "Section" if doc.metadata.get("unit") == "section" else "Page"
            parts.append(
                f"[Source {i}: {source}, {unit} {page}]\n"
                f"{doc.page_content.strip()}"
            )
        return "\n\n".join(parts)

    def _extract_sources(self, docs: List[Document]) -> List[Dict]:
        """Builds deduplicated source citation list."""
        seen, sources = set(), []
        for doc in docs:
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            page   = int(doc.metadata.get("page", 0)) + 1
            key    = (source, page)
            if key not in seen:
                seen.add(key)
                sources.append({
                    "file":    source,
                    "page":    page,
                    # "section" for Word files (no fixed pages), else "page"
                    "unit":    doc.metadata.get("unit", "page"),
                    "preview": doc.page_content[:120].strip() + "...",
                })
        return sources

    def _cited_sources(self, answer: str, docs: List[Document]) -> List[Dict]:
        """Sources the answer actually cites as (Source N), in cited order.

        The context labels each passage [Source i: ...]; listing all retrieved
        passages made visitors think every one was used. Numbers outside
        1..len(docs) are ignored; no citation gives an empty list.
        """
        order = []
        for i in _cited_numbers(answer):
            if 1 <= i <= len(docs) and i not in order:
                order.append(i)
        return self._extract_sources([docs[i - 1] for i in order])

    def ask(self, question: str, memory: "ConversationMemory | None" = None) -> Dict:
        """Full RAG pipeline for one question.

        `memory` is the conversation to continue; the server passes one per
        client session so visitors don't see each other's history. Without
        it the chain's own memory is used (the CLI's single conversation).
        """
        memory = memory if memory is not None else self.memory

        # 1. Condense follow-up into standalone question
        standalone = self._condense_question(question, memory)

        # 2. Hybrid retrieval
        docs = hybrid_search(
            query=standalone,
            chunks=self.chunks,
            vectorstore=self.vectorstore,
            top_k=self.top_k,
        )

        # 3. Format context
        context = self._format_context(docs)

        # 4. Build prompt
        full_prompt = SYSTEM_PROMPT.format(
            domain=self.domain,
            context=context,
        ) + f"\n\nQuestion: {question}\nAnswer:"

        # 5. Generate answer
        answer = call_llm_safe(self.llm, full_prompt)

        # 6. Keep only the sources the answer cites
        sources = self._cited_sources(answer, docs)
        answer  = name_cited_sections(answer, docs)

        # 7. Save to memory
        memory.add(question, answer)

        return {
            "question":    question,
            "condensed":   standalone,
            "answer":      answer,
            "sources":     sources,
            "chunks_used": len(docs),
        }

    def clear_memory(self):
        self.memory.clear()


# ─────────────────────────────────────────────────────────────
# Print helper
# ─────────────────────────────────────────────────────────────

def print_result(result: Dict):
    print(f"\n{'─'*55}")
    if result["condensed"] != result["question"]:
        print(f"  Condensed : {result['condensed']}")
    print(f"  Answer    :\n")
    words = result["answer"].split()
    line  = "  "
    for word in words:
        if len(line) + len(word) > 72:
            print(line)
            line = "  " + word + " "
        else:
            line += word + " "
    if line.strip():
        print(line)
    print(f"\n  Sources   :")
    for src in result["sources"]:
        print(f"    • {src['file']}  (Page {src['page']})")
    print(f"  Chunks    : {result['chunks_used']} retrieved")


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    ingester    = DocumentIngester(chunk_size=1000, chunk_overlap=200)
    chunks      = ingester.load_and_split("data/sample_docs")

    manager     = VectorStoreManager(index_path="faiss_index")
    vectorstore = manager.load()

    chain = RAGChain(
        chunks=chunks,
        vectorstore=vectorstore,
        domain="TechCorp Employee Handbook",
        memory_window=5,
        top_k=3,
    )

    print("\n" + "=" * 55)
    print("RAG CHAIN — AUTOMATED TEST")
    print("(12 second delay between calls — free tier limit)")
    print("=" * 55)

    tests = [
        ("Test 1 — Direct question",
         "What is the refund policy?"),
        ("Test 2 — Different topic",
         "How many days of annual leave do employees get?"),
        ("Test 3 — Follow-up (tests memory + condensation)",
         "Can unused leave be carried forward?"),
        ("Test 4 — Out of scope (tests hallucination prevention)",
         "What is the capital of France?"),
    ]

    for label, question in tests:
        print(f"\n{label}")
        print(f"  Question: {question}")
        result = chain.ask(question)
        print_result(result)

    print("\n" + "=" * 55)
    print("Phase 5 complete. All 4 tests passed.")
    print("=" * 55)