"""
ingester.py  —  Phase 2: Document Ingestion

Responsibilities:
  1. Load PDF / TXT files from a folder
  2. Split them into overlapping chunks
  3. Attach metadata (source filename, page number) to every chunk

Key concepts:
  - PyPDFLoader     : reads a PDF page by page
  - RecursiveCharacterTextSplitter : splits text intelligently
  - Document        : LangChain object = text content + metadata dict
  - chunk_size      : max characters per chunk (1000)
  - chunk_overlap   : characters shared between adjacent chunks (200)
"""
import os
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DocumentIngester:
    """
    Loads documents from disk and splits them into chunks
    ready for embedding and vector storage.
    Usage:
        ingester = DocumentIngester()
        chunks   = ingester.load_and_split("data/sample_docs")
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap
        # RecursiveCharacterTextSplitter tries separators IN ORDER:
        #  "\n\n" → paragraph break  (best, most context preserved)
        #  "\n"   → line break
        #  ". "   → sentence end
        #  " "    → word boundary
        #  ""     → character split (last resort)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            add_start_index=True,   # lets split() map each chunk back to its page
        )

    # ── Loaders ───────────────────────────────────────────────
    def load_pdf(self, path: str) -> List[Document]:
        """
        Loads a PDF file page by page.
        Returns one Document per page, each with metadata:
          {"source": "path/to/file.pdf", "page": 0}
        """
        loader = PyPDFLoader(path)
        return loader.load()

    def load_txt(self, path: str) -> List[Document]:
        """Loads a plain text file as a single Document."""
        loader = TextLoader(path, encoding="utf-8")
        return loader.load()

    def load_directory(self, dir_path: str) -> List[Document]:
        """
        Scans a folder recursively.
        Loads all .pdf, .docx and .txt files found.
        Returns a flat list of all pages/documents.
        """
        docs = []
        path = Path(dir_path)

        for pdf in path.rglob("*.pdf"):
            pages = self.load_pdf(str(pdf))
            docs.extend(pages)
            print(f"  Loaded : {pdf.name}  ({len(pages)} page(s))")

        for docx in path.rglob("*.docx"):
            sections = self.load_bytes(docx.name, docx.read_bytes())
            docs.extend(sections)
            print(f"  Loaded : {docx.name}  ({len(sections)} section(s))")

        for txt in path.rglob("*.txt"):
            loaded = self.load_txt(str(txt))
            docs.extend(loaded)
            print(f"  Loaded : {txt.name}  ({len(loaded)} doc(s))")

        print(f"  Total raw documents : {len(docs)}")
        return docs

    # ── Splitter ──────────────────────────────────────────────
    def split(self, docs: List[Document]) -> List[Document]:
        """
        Splits documents into overlapping chunks.

        The pages (or sections) of one file are joined first and split as one
        text, so a sentence that runs over a page break stays in one chunk.
        (Splitting page by page cut "Sick leave is provided / separately at
        10 days per year" in two, and the model then read "10 days" as the
        annual leave.) Each chunk keeps the page/section where it starts.
        Adds chunk_index to metadata for traceability.
        """
        from bisect import bisect_right

        # PDF pages of one file are joined; Word sections (split at headings)
        # are real topic breaks, so each section is split on its own and a
        # chunk's "section N" citation stays exact.
        by_source: "dict[tuple, list[Document]]" = {}
        for doc in docs:
            if doc.page_content.strip():
                key = (doc.metadata.get("source", ""),
                       doc.metadata.get("page") if doc.metadata.get("unit") == "section" else None)
                by_source.setdefault(key, []).append(doc)

        chunks: List[Document] = []
        for parts in by_source.values():
            starts, joined = [], ""
            for part in parts:
                # A page that ends mid-sentence continues on the next page:
                # join with a space, not a paragraph break the splitter would
                # happily cut at.
                if joined and not joined.rstrip().endswith((".", "!", "?", ":", ";")):
                    joined = joined.rstrip() + " "
                starts.append(len(joined))
                joined += part.page_content.strip() + "\n\n"
            for piece in self.splitter.create_documents([joined]):
                start = max(0, piece.metadata.get("start_index", 0))
                origin = parts[max(0, bisect_right(starts, start) - 1)]
                piece.metadata = {**origin.metadata, "start_index": start}
                chunks.append(piece)

        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i

        print(f"  Chunks created : {len(chunks)}")
        print(f"  chunk_size     : {self.chunk_size} chars")
        print(f"  chunk_overlap  : {self.chunk_overlap} chars")
        return chunks

    # ── In-memory upload ──────────────────────────────────────
    def load_bytes(self, name: str, data: bytes) -> List[Document]:
        """
        Reads one uploaded PDF, DOCX or TXT straight from memory (nothing is
        written to disk). Same metadata as the folder loaders:
          {"source": name, "page": 0-based page number}
        Word files have no fixed pages, so for .docx "page" is the 0-based
        section number (a new section starts at each heading) and
        metadata["unit"] is "section".
        Pages without extractable text (e.g. scanned images) are skipped.
        """
        suffix = Path(name).suffix.lower()
        if suffix == ".pdf":
            from io import BytesIO
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(data))
            docs = []
            for i, page in enumerate(reader.pages):
                text = (page.extract_text() or "").strip()
                if text:
                    docs.append(Document(page_content=text,
                                         metadata={"source": name, "page": i}))
            return docs
        if suffix == ".docx":
            return self._load_docx(name, data)
        if suffix == ".txt":
            text = data.decode("utf-8").strip()
            return [Document(page_content=text, metadata={"source": name, "page": 0})] if text else []
        raise ValueError(f"Unsupported file type: {suffix or '(none)'}")

    # Limits for .docx (a zip file): refuse archives that expand to more than
    # this, so a small upload cannot unpack into gigabytes in memory.
    DOCX_MAX_UNPACKED_BYTES = 60 * 1024 * 1024
    DOCX_MAX_FILES = 2000

    def _load_docx(self, name: str, data: bytes) -> List[Document]:
        """Paragraphs and tables of a Word file, in order, split into
        sections at headings. Table rows become "cell | cell | cell" lines."""
        import zipfile
        from io import BytesIO
        from docx import Document as DocxDocument
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        with zipfile.ZipFile(BytesIO(data)) as archive:
            infos = archive.infolist()
            if (len(infos) > self.DOCX_MAX_FILES
                    or sum(i.file_size for i in infos) > self.DOCX_MAX_UNPACKED_BYTES):
                raise ValueError("Word file unpacks to too much data")

        word = DocxDocument(BytesIO(data))
        sections: List[List[str]] = [[]]
        for child in word.element.body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                para  = Paragraph(child, word)
                text  = para.text.strip()
                style = (para.style.name if para.style is not None else "").lower()
                if style.startswith(("heading", "title")) and sections[-1]:
                    sections.append([])
                if text:
                    sections[-1].append(text)
            elif tag == "tbl":
                for row in Table(child, word).rows:
                    cells = []
                    for cell in row.cells:          # merged cells repeat; keep one
                        text = cell.text.strip()
                        if text and (not cells or cells[-1] != text):
                            cells.append(text)
                    if cells:
                        sections[-1].append(" | ".join(cells))

        return [
            Document(page_content="\n".join(lines),
                     metadata={"source": name, "page": i, "unit": "section"})
            for i, lines in enumerate(s for s in sections if s)
        ]

    # ── Main entry point ──────────────────────────────────────
    def load_and_split(self, dir_path: str) -> List[Document]:
        """Loads all docs from dir_path and splits into chunks."""
        print(f"\nIngesting: {dir_path}")
        print("-" * 40)
        docs   = self.load_directory(dir_path)
        chunks = self.split(docs)
        print("-" * 40)
        return chunks


# ── Inspection helper ─────────────────────────────────────────
def inspect_chunks(chunks: List[Document], show: int = 3) -> None:
    """
    Prints the first `show` chunks in detail.
    Used during development to verify chunking output.
    """
    print(f"\nShowing first {show} of {len(chunks)} chunks:")
    for i, chunk in enumerate(chunks[:show]):
        print(f"\n{'─' * 48}")
        print(f"  Chunk #       : {i}")
        print(f"  Source        : {chunk.metadata.get('source', 'unknown')}")
        print(f"  Page          : {chunk.metadata.get('page', 'N/A')}")
        print(f"  Chunk index   : {chunk.metadata.get('chunk_index', 'N/A')}")
        print(f"  Length        : {len(chunk.page_content)} characters")
        print(f"  Preview       :")
        print(f"  {chunk.page_content[:300].strip()}")
        print(f"  ...")


# ── Entry point ───────────────────────────────────────────────
if __name__ == "__main__":
    ingester = DocumentIngester(chunk_size=1000, chunk_overlap=200)
    chunks   = ingester.load_and_split("data/sample_docs")

    inspect_chunks(chunks, show=3)

    print(f"\n{'─' * 48}")
    print("Full text of chunk #0:\n")
    print(chunks[0].page_content)
    print(f"\nMetadata of chunk #0:")
    print(chunks[0].metadata)
    print(f"\n  Total chunks ready for embedding: {len(chunks)}")