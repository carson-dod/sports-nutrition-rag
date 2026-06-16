"""
Sports Nutrition & Body Composition RAG Pipeline
Author: Carson Dodd | UVA Systems Engineering '27
Stack: LangChain + FAISS + sentence-transformers + Anthropic Claude
Domain: Protein synthesis, fiber & gut health, clean ingredients, training & recovery
"""

import os
import time
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

import anthropic
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document


@dataclass
class RAGConfig:
    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200
    # Retrieval
    top_k: int = 5
    # Models
    embedding_model: str = "all-MiniLM-L6-v2"   # free, runs locally
    claude_model: str = "claude-sonnet-4-6"
    # Storage
    faiss_index_path: str = "data/faiss_index"
    data_dir: str = "data/papers"


SYSTEM_PROMPT = """You are a precise sports nutrition and exercise science assistant.
Answer questions strictly based on the research excerpts provided.
Cite the source for every claim you make.
If the evidence is insufficient to answer, say so clearly — do not speculate or pull from general knowledge.
Keep answers focused, practical, and grounded in the research."""


class NutritionRAGPipeline:
    """
    RAG pipeline for sports nutrition and body composition research.

    Architecture:
        Ingest (PubMed / PDFs)
            → Chunk (RecursiveCharacterTextSplitter)
            → Embed (sentence-transformers, local, free)
            → Index (FAISS, local)
            → Retrieve (cosine similarity, top-k)
            → Generate (Anthropic Claude, grounded in retrieved chunks)
    """

    def __init__(self, config: Optional[RAGConfig] = None):
        self.cfg = config or RAGConfig()
        self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.embeddings = HuggingFaceEmbeddings(model_name=self.cfg.embedding_model)
        self.vectorstore: Optional[FAISS] = None
        self._last_sources: list[Document] = []

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.cfg.chunk_size,
            chunk_overlap=self.cfg.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ── Ingestion ──────────────────────────────────────────────────────────────

    def load_pdfs(self, directory: str) -> list[Document]:
        path = Path(directory)
        if not path.exists():
            print(f"[ingest] {directory} not found — skipping")
            return []
        loader = DirectoryLoader(directory, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True)
        docs = loader.load()
        print(f"[ingest] Loaded {len(docs)} pages from PDFs")
        return docs

    def load_urls(self, urls: list[str]) -> list[Document]:
        print(f"[ingest] Scraping {len(urls)} URLs...")
        loader = WebBaseLoader(urls)
        docs = loader.load()
        print(f"[ingest] Loaded {len(docs)} pages from web")
        return docs

    # ── Chunking ───────────────────────────────────────────────────────────────

    def chunk_documents(self, docs: list[Document]) -> list[Document]:
        chunks = self.splitter.split_documents(docs)
        print(f"[chunk]  {len(docs)} docs → {len(chunks)} chunks "
              f"(size={self.cfg.chunk_size}, overlap={self.cfg.chunk_overlap})")
        return chunks

    # ── Indexing ───────────────────────────────────────────────────────────────

    def build_index(self, chunks: list[Document]) -> None:
        print(f"[embed]  Embedding {len(chunks)} chunks with {self.cfg.embedding_model}...")
        t0 = time.time()
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        print(f"[index]  Built in {time.time() - t0:.1f}s")
        Path(self.cfg.faiss_index_path).mkdir(parents=True, exist_ok=True)
        self.vectorstore.save_local(self.cfg.faiss_index_path)
        print(f"[index]  Saved to {self.cfg.faiss_index_path}/")

    def load_index(self) -> None:
        self.vectorstore = FAISS.load_local(
            self.cfg.faiss_index_path,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        print(f"[index]  Loaded from {self.cfg.faiss_index_path}/")

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def retrieve(self, question: str) -> str:
        if not self.vectorstore:
            raise RuntimeError("No index loaded.")
        docs = self.vectorstore.similarity_search(question, k=self.cfg.top_k)
        self._last_sources = docs
        return "\n\n---\n\n".join(
            f"[Source: {d.metadata.get('source', 'unknown')} | "
            f"Page: {d.metadata.get('page', '?')}]\n{d.page_content}"
            for d in docs
        )

    # ── Generation ─────────────────────────────────────────────────────────────

    def query(self, question: str) -> dict:
        """Run a question through the full RAG pipeline."""
        t0 = time.time()
        context = self.retrieve(question)

        response = self.client.messages.create(
            model=self.cfg.claude_model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"RESEARCH CONTEXT:\n{context}\n\nQUESTION:\n{question}"
                }
            ]
        )

        return {
            "answer": response.content[0].text,
            "sources": [
                {
                    "source": d.metadata.get("source", "unknown"),
                    "page": d.metadata.get("page", "—"),
                    "excerpt": d.page_content[:200] + "...",
                }
                for d in self._last_sources
            ],
            "latency_ms": round((time.time() - t0) * 1000, 1),
        }

    # ── Full Pipeline ──────────────────────────────────────────────────────────

    def build(self, data_dir: str, urls: Optional[list[str]] = None) -> None:
        """First-run: ingest → chunk → embed → index."""
        docs = self.load_pdfs(data_dir)
        if urls:
            docs += self.load_urls(urls)
        if not docs:
            raise ValueError("No documents loaded. Add PDFs or pass URLs.")
        chunks = self.chunk_documents(docs)
        self.build_index(chunks)