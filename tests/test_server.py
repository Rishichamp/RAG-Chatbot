"""API tests that need no Gemini key: embedding + LLM are replaced by fakes,
but document parsing, chunking and the chat rules run for real."""
import sys
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from fpdf import FPDF

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import server  # noqa: E402
from rag_chain import ConversationMemory, RAGChain  # noqa: E402


class FakeChain:
    """Answers with the text of the chunks it was built from, plus the
    history it was given — so a test can see exactly which document and
    which conversation a chat is using."""

    def __init__(self, chunks, document_name):
        self.chunks = chunks
        self.document_name = document_name

    def ask(self, question, memory):
        text = " ".join(c.page_content for c in self.chunks)
        answer = f"[{self.document_name}] {text} | history: {memory.format_history()}"
        memory.add(question, answer)
        return {"question": question, "answer": answer,
                "sources": [{"file": self.document_name, "page": 1, "preview": ""}],
                "chunks_used": len(self.chunks)}


@pytest.fixture
def built(monkeypatch):
    """Records every index build (one per uploaded document)."""
    calls = []

    def fake_build(chunks, name):
        calls.append(name)
        return FakeChain(chunks, name)

    monkeypatch.setattr(server, "build_chain", fake_build)
    return calls


@pytest.fixture
def client(built):
    server.chats.clear()
    server.upload_limiter.reset()
    server.message_limiter.reset()
    with TestClient(server.app) as c:
        yield c


def make_pdf(text: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


def new_chat(client) -> str:
    r = client.post("/chats")
    assert r.status_code == 201
    return r.json()["chat_id"]


def upload(client, chat_id, name, data, mime="text/plain"):
    return client.post(f"/chats/{chat_id}/document", files={"file": (name, data, mime)})


def ask(client, chat_id, question):
    return client.post(f"/chats/{chat_id}/messages", json={"question": question})


# ── One document per chat ─────────────────────────────────────

def test_chat_answers_only_from_its_own_document(client):
    a = new_chat(client)
    r = upload(client, a, "cats.pdf", make_pdf("Cats sleep sixteen hours a day."), "application/pdf")
    assert r.status_code == 200, r.text
    assert r.json()["document"] == "cats.pdf" and r.json()["chunks"] >= 1

    reply = ask(client, a, "How long do cats sleep?").json()
    assert reply["document"] == "cats.pdf"
    assert "sixteen hours" in reply["answer"]
    assert reply["sources"][0]["file"] == "cats.pdf"


def test_second_document_in_same_chat_is_refused(client, built):
    a = new_chat(client)
    assert upload(client, a, "first.txt", b"alpha facts").status_code == 200
    r = upload(client, a, "second.txt", b"beta facts")
    assert r.status_code == 409
    assert "new chat" in r.json()["detail"].lower()
    # the chat still uses only its first document
    assert built == ["first.txt"]
    answer = ask(client, a, "what?").json()["answer"]
    assert "alpha" in answer and "beta" not in answer


def test_new_chat_can_use_another_document(client):
    a, b = new_chat(client), new_chat(client)
    assert a != b
    assert upload(client, a, "a.txt", b"apples are red").status_code == 200
    assert upload(client, b, "b.txt", b"bananas are yellow").status_code == 200
    ans_a = ask(client, a, "colour?").json()["answer"]
    ans_b = ask(client, b, "colour?").json()["answer"]
    assert "apples" in ans_a and "bananas" not in ans_a
    assert "bananas" in ans_b and "apples" not in ans_b


def test_chats_keep_separate_history(client):
    a, b = new_chat(client), new_chat(client)
    upload(client, a, "a.txt", b"doc a")
    upload(client, b, "b.txt", b"doc b")
    ask(client, a, "my secret is 42")
    other = ask(client, b, "what was said before?").json()["answer"]
    assert "42" not in other
    again = ask(client, a, "and now?").json()["answer"]
    assert "my secret is 42" in again
    assert client.get(f"/chats/{a}").json()["history"][0]["human"] == "my secret is 42"


def test_question_before_upload_is_refused(client):
    a = new_chat(client)
    r = ask(client, a, "anything?")
    assert r.status_code == 409
    assert "upload" in r.json()["detail"].lower()


def test_parallel_uploads_to_one_chat_index_only_one(client, monkeypatch):
    started, release = threading.Event(), threading.Event()
    names = []

    def slow_build(chunks, name):
        names.append(name)
        started.set()
        release.wait(5)
        return FakeChain(chunks, name)

    monkeypatch.setattr(server, "build_chain", slow_build)
    a = new_chat(client)
    results = {}
    t = threading.Thread(target=lambda: results.setdefault("first", upload(client, a, "one.txt", b"one")))
    t.start()
    assert started.wait(5)
    second = upload(client, a, "two.txt", b"two")   # arrives while the first is indexing
    release.set()
    t.join(5)
    assert results["first"].status_code == 200
    assert second.status_code == 409
    assert names == ["one.txt"]


def test_failed_upload_frees_the_slot(client, monkeypatch):
    a = new_chat(client)
    assert upload(client, a, "empty.txt", b"   ").status_code == 400      # no text
    assert upload(client, a, "ok.txt", b"real text").status_code == 200    # slot still free

    b = new_chat(client)
    monkeypatch.setattr(server, "build_chain", lambda c, n: (_ for _ in ()).throw(RuntimeError("quota")))
    assert upload(client, b, "x.txt", b"text").status_code == 503
    assert client.get(f"/chats/{b}").json()["document"] is None


# ── Chat ids and lifetime ─────────────────────────────────────

def test_unknown_or_malformed_chat_id(client):
    assert client.get("/chats/" + "x" * 32).status_code == 404
    assert ask(client, "y" * 32, "hi").status_code == 404
    assert client.get("/chats/short").status_code == 422
    assert client.get("/chats/..%2F..%2Fetc").status_code in (404, 422)


def test_delete_chat(client):
    a = new_chat(client)
    upload(client, a, "a.txt", b"text")
    assert client.delete(f"/chats/{a}").status_code == 200
    assert client.get(f"/chats/{a}").status_code == 404


def test_store_expires_idle_and_oldest_chats(monkeypatch):
    store = server.ChatStore(max_chats=2, ttl_seconds=60)
    clock = [1000.0]
    monkeypatch.setattr(server.time, "time", lambda: clock[0])
    first = store.create()
    second = store.create()
    third = store.create()                      # over the cap: the oldest goes
    with pytest.raises(server.HTTPException):
        store.get(first.id)
    assert store.get(second.id) and store.get(third.id)
    clock[0] += 61                              # idle past the TTL
    with pytest.raises(server.HTTPException):
        store.get(third.id)


# ── Upload validation and limits ──────────────────────────────

def test_upload_validation(client):
    a = new_chat(client)
    assert upload(client, a, "x.pdf", b"<html>", "application/pdf").status_code == 400
    assert upload(client, a, "x.txt", "hi".encode("utf-16")).status_code == 400
    assert upload(client, a, "x.exe", b"MZ", "application/octet-stream").status_code == 400
    assert upload(client, a, "noext", b"hi").status_code == 400
    # path parts in the name are dropped, never used as a location
    r = upload(client, a, "../../evil.txt", b"hello")
    assert r.status_code == 200 and r.json()["document"] == "evil.txt"


def test_upload_size_and_length_limits(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 10)
    a = new_chat(client)
    assert upload(client, a, "big.txt", b"x" * 11).status_code == 413
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 10_000_000)
    monkeypatch.setattr(server, "MAX_CHUNKS", 1)
    long_text = ("word " * 400).encode()                    # ~2000 chars → several chunks
    assert upload(client, a, "long.txt", long_text).status_code == 413
    assert upload(client, a, "short.txt", b"short").status_code == 200


def test_rate_limits(client, monkeypatch):
    monkeypatch.setattr(server, "upload_limiter", server.RateLimiter(1))
    monkeypatch.setattr(server, "message_limiter", server.RateLimiter(1))
    a, b = new_chat(client), new_chat(client)
    assert upload(client, a, "a.txt", b"text").status_code == 200
    assert upload(client, b, "b.txt", b"text").status_code == 429
    assert ask(client, a, "one").status_code == 200
    assert ask(client, a, "two").status_code == 429


def test_question_limits(client):
    a = new_chat(client)
    upload(client, a, "a.txt", b"text")
    assert ask(client, a, "   ").status_code == 400
    assert ask(client, a, "x" * 2001).status_code == 422


def test_page_and_health(client):
    assert client.get("/health").json() == {"status": "ok"}
    page = client.get("/")
    assert page.status_code == 200 and "New chat" in page.text
    assert client.get("/status").json()["allowed_types"] == [".docx", ".pdf", ".txt"]


def test_pdf_pages_keep_page_numbers():
    from ingester import DocumentIngester

    pdf = FPDF()
    for text in ("first page text", "second page text"):
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.cell(0, 10, text)
    docs = DocumentIngester().load_bytes("two.pdf", bytes(pdf.output()))
    assert [d.metadata["page"] for d in docs] == [0, 1]
    assert all(d.metadata["source"] == "two.pdf" for d in docs)


# ── RAG chain ─────────────────────────────────────────────────

def test_chain_uses_given_memory(monkeypatch):
    """RAGChain.ask must read and write the memory it is given, not its own."""
    import rag_chain

    calls = []
    monkeypatch.setattr(rag_chain, "call_llm_safe", lambda llm, prompt, delay=0: calls.append(prompt) or "ans")
    monkeypatch.setattr(rag_chain, "hybrid_search", lambda **kw: [])
    chain = RAGChain.__new__(RAGChain)
    chain.memory, chain.domain, chain.top_k, chain.chunks, chain.vectorstore, chain.llm = (
        ConversationMemory(), "x", 3, [], None, None)
    mine = ConversationMemory()
    mine.add("earlier question", "earlier answer")
    chain.ask("follow up", memory=mine)
    assert "earlier question" in calls[0]          # condensed with this session's history
    assert chain.memory.is_empty()                  # the shared memory was not touched
    assert mine.history[-1]["human"] == "follow up"


def test_chain_searches_only_its_own_chunks(monkeypatch):
    """The retrieval step gets this chat's chunks and index, nothing global."""
    import rag_chain

    seen = {}
    monkeypatch.setattr(rag_chain, "call_llm_safe", lambda llm, prompt, delay=0: "ans")
    monkeypatch.setattr(rag_chain, "hybrid_search", lambda **kw: seen.update(kw) or [])
    chain = RAGChain.__new__(RAGChain)
    mine_chunks, mine_index = ["chunk-of-this-chat"], object()
    chain.memory, chain.domain, chain.top_k, chain.chunks, chain.vectorstore, chain.llm = (
        ConversationMemory(), "x", 3, mine_chunks, mine_index, None)
    chain.ask("q", memory=ConversationMemory())
    assert seen["chunks"] is mine_chunks and seen["vectorstore"] is mine_index


def test_llm_errors_are_reported_clearly(client, monkeypatch):
    """A failing Gemini call tells the visitor why (quota, model, key), never a raw trace."""
    from rag_chain import describe_llm_error

    assert "quota" in describe_llm_error(Exception("429 RESOURCE_EXHAUSTED"))
    assert "not found" in describe_llm_error(Exception("404 NOT_FOUND models/x"))
    assert "key" in describe_llm_error(Exception("400 API_KEY_INVALID"))

    class Failing(FakeChain):
        def ask(self, question, memory):
            raise RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")

    monkeypatch.setattr(server, "build_chain", lambda chunks, name: Failing(chunks, name))
    a = new_chat(client)
    assert upload(client, a, "a.txt", b"text").status_code == 200
    r = ask(client, a, "hi")
    assert r.status_code == 503 and "quota" in r.json()["detail"]


# ── Word (.docx) uploads ──────────────────────────────────────

def make_docx(sections) -> bytes:
    """sections: list of (heading, [paragraphs], [table rows] or None)."""
    from io import BytesIO
    from docx import Document as Docx

    doc = Docx()
    for heading, paragraphs, rows in sections:
        doc.add_heading(heading, level=1)
        for text in paragraphs:
            doc.add_paragraph(text)
        if rows:
            table = doc.add_table(rows=0, cols=len(rows[0]))
            for row in rows:
                for cell, value in zip(table.add_row().cells, row):
                    cell.text = value
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def test_docx_upload_reads_paragraphs_and_tables(client):
    data = make_docx([
        ("Allowances", ["Meal allowance depends on the trip."],
         [["Trip type", "Per day"], ["Domestic", "USD 40"], ["International", "USD 75"]]),
        ("Claims", ["Submit claims within 30 days."], None),
    ])
    a = new_chat(client)
    r = upload(client, a, "policy.docx", data, DOCX_MIME)
    assert r.status_code == 200, r.text
    assert r.json()["document"] == "policy.docx"
    answer = ask(client, a, "allowance?").json()["answer"]
    assert "International | USD 75" in answer       # table rows kept as text
    assert "within 30 days" in answer


def test_docx_sections_are_cited_as_sections():
    from ingester import DocumentIngester

    data = make_docx([("First", ["alpha text"], None), ("Second", ["beta text"], None)])
    ing = DocumentIngester()
    chunks = ing.split(ing.load_bytes("p.docx", data))
    assert [(c.metadata["unit"], c.metadata["page"]) for c in chunks] == [("section", 0), ("section", 1)]
    assert "alpha" in chunks[0].page_content and "beta" in chunks[1].page_content

    chain = RAGChain.__new__(RAGChain)
    sources = chain._extract_sources(chunks)
    assert sources[1]["unit"] == "section" and sources[1]["page"] == 2


def test_fake_or_oversized_docx_is_refused(client, monkeypatch):
    a = new_chat(client)
    assert upload(client, a, "x.docx", b"not a zip", DOCX_MIME).status_code == 400
    assert upload(client, a, "x.docx", b"PK\x03\x04broken", DOCX_MIME).status_code == 400

    from ingester import DocumentIngester
    limit = DocumentIngester.DOCX_MAX_UNPACKED_BYTES
    monkeypatch.setattr(DocumentIngester, "DOCX_MAX_UNPACKED_BYTES", 100)   # "zip bomb" guard
    data = make_docx([("Big", ["x" * 500], None)])
    assert upload(client, a, "big.docx", data, DOCX_MIME).status_code == 400
    monkeypatch.setattr(DocumentIngester, "DOCX_MAX_UNPACKED_BYTES", limit)
    assert upload(client, a, "ok.docx", data, DOCX_MIME).status_code == 200  # the chat slot is still free


def test_sample_docx_in_repo_is_readable():
    from ingester import DocumentIngester

    path = Path(__file__).resolve().parents[1] / "data" / "test_docs" / "travel_policy.docx"
    docs = DocumentIngester().load_bytes(path.name, path.read_bytes())
    text = "\n".join(d.page_content for d in docs)
    assert "International | USD 75 | USD 20" in text
    assert "GBP 220 in London" in text


# ── Chunking keeps sentences whole across page breaks ─────────

def test_sentence_over_a_page_break_stays_in_one_chunk():
    """The sample handbook breaks "Sick leave is provided / separately at 10
    days per year" across pages 1-2. Split page by page, the model read
    "10 days" as the annual leave; joined, the facts stay together."""
    from ingester import DocumentIngester

    path = Path(__file__).resolve().parents[1] / "data" / "sample_docs" / "company_handbook.pdf"
    ing = DocumentIngester()
    chunks = ing.split(ing.load_bytes(path.name, path.read_bytes()))
    leave = [c for c in chunks if "Sick leave is provided separately at 10 days per year" in c.page_content]
    assert leave, "the sick-leave sentence was cut at the page break"
    assert "20 days of paid annual leave" in leave[0].page_content
    assert "carried forward" in leave[0].page_content
    assert leave[0].metadata["page"] == 0          # cited from the page it starts on


def test_chats_read_five_passages(monkeypatch):
    """build_chain asks for 5 passages per question (3 missed the right one)."""
    seen = {}
    monkeypatch.setenv("GOOGLE_API_KEY", "test")
    monkeypatch.setattr(server, "_faiss_from_documents", lambda chunks, emb: "index")
    import rag_chain
    monkeypatch.setattr(rag_chain.RAGChain, "__init__", lambda self, **kw: seen.update(kw))
    server.build_chain(["chunk"], "doc.pdf")
    assert seen["top_k"] == 5 and seen["vectorstore"] == "index"


# ── Sources list shows only what the answer cites ─────────────

def _chain_answering(monkeypatch, answer, docs):
    import rag_chain

    monkeypatch.setattr(rag_chain, "call_llm_safe", lambda llm, prompt, delay=0: answer)
    monkeypatch.setattr(rag_chain, "hybrid_search", lambda **kw: docs)
    chain = RAGChain.__new__(RAGChain)
    chain.memory, chain.domain, chain.top_k, chain.chunks, chain.vectorstore, chain.llm = (
        ConversationMemory(), "x", 5, [], None, None)
    return chain.ask("q", memory=ConversationMemory())


def _sections(*pages):
    from langchain_core.documents import Document
    return [Document(page_content=f"text of section {p}",
                     metadata={"source": "p.docx", "page": p - 1, "unit": "section"})
            for p in pages]


def test_only_cited_sources_are_returned_in_cited_order(monkeypatch):
    docs = _sections(2, 4, 5, 1, 3)               # retrieved order: Source 1 = section 2 ...
    r = _chain_answering(monkeypatch, "The CFO (Source 3). Also X (Sources 1 and 3).", docs)
    assert [s["page"] for s in r["sources"]] == [5, 2]
    assert set(r["sources"][0]) == {"file", "page", "unit", "preview"}
    assert r["sources"][0]["unit"] == "section"
    assert r["chunks_used"] == 5

    r = _chain_answering(monkeypatch, "A (Source 4, 2) and B (Sources 1-2).", docs)
    assert [s["page"] for s in r["sources"]] == [1, 4, 2]


def test_answer_without_citation_has_no_sources(monkeypatch):
    r = _chain_answering(monkeypatch, "I don't have that information in the provided documents.",
                         _sections(1, 2))
    assert r["sources"] == [] and r["chunks_used"] == 2


def test_out_of_range_citations_are_ignored(monkeypatch):
    r = _chain_answering(monkeypatch, "Yes (Source 0). No (Source 7). Maybe (Source 2).", _sections(1, 2))
    assert [s["page"] for s in r["sources"]] == [2]


def test_same_page_cited_twice_is_listed_once(monkeypatch):
    from langchain_core.documents import Document
    docs = [Document(page_content=t, metadata={"source": "h.pdf", "page": 0}) for t in ("a", "b")]
    r = _chain_answering(monkeypatch, "A (Source 1). B (Source 2).", docs)
    assert r["sources"] == [{"file": "h.pdf", "page": 1, "unit": "page", "preview": "a..."}]


def test_answer_names_sections_instead_of_source_numbers(monkeypatch):
    docs = _sections(2, 4, 5, 1, 3)               # Source 1 = section 2, Source 3 = section 5
    r = _chain_answering(monkeypatch, "The CFO (Source 1). Hotels (Sources 3 and 1). Odd (Source 9).", docs)
    assert r["answer"] == "The CFO (section 2). Hotels (sections 5 and 2). Odd (Source 9)."


def test_answer_names_pages_and_files(monkeypatch):
    from langchain_core.documents import Document
    one_pdf = [Document(page_content="a", metadata={"source": "h.pdf", "page": p}) for p in (1, 0)]
    r = _chain_answering(monkeypatch, "Leave (Source 1, 2).", one_pdf)
    assert r["answer"] == "Leave (pages 2 and 1)."

    two_files = [Document(page_content="a", metadata={"source": "data/h.pdf", "page": 0}),
                 Document(page_content="b", metadata={"source": "p.docx", "page": 2, "unit": "section"})]
    r = _chain_answering(monkeypatch, "Both (Sources 1 and 2).", two_files)
    assert r["answer"] == "Both (h.pdf page 1 and p.docx section 3)."
