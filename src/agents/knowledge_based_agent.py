"""Knowledge Base Agent with advanced RAG features."""

import os
import logging
import math
from datetime import datetime
from dataclasses import dataclass
from typing import List, Dict, Any
from pathlib import Path

# Disable telemetry
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"

from src.agents.base import SupportAgent
from src.contracts.agent_interface import KBAgentUpdate
from src.monitoring.tracer import monitor_agent_execution
from src.orchestration.state import ConversationState
from src.utils.config import settings
from src.utils.error_handling import with_agent_error_handling

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from chromadb.config import Settings
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Search result data class."""
    content: str
    metadata: Dict[str, Any]
    score: float
    source: str

    @property
    def filename(self) -> str:
        return Path(self.source).name if self.source != "unknown" else "unknown"


class DocumentLoader:
    """Loads documents from knowledge base."""

    ENCODINGS = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']

    @classmethod
    def load(cls, kb_dir: Path) -> List:
        """Load all .txt files from directory."""
        documents = []

        if not kb_dir.exists():
            return documents

        for file_path in kb_dir.glob("*.txt"):
            if doc := cls._load_file(file_path):
                documents.append(doc)
                logger.debug(f"Loaded: {file_path.name}")

        logger.info(f"Loaded {len(documents)} documents")
        return documents

    @classmethod
    def _load_file(cls, file_path: Path):
        """Load single file with encoding fallbacks."""
        for encoding in cls.ENCODINGS:
            try:
                loader = TextLoader(str(file_path), encoding=encoding)
                return loader.load()[0]
            except:
                continue

        # Fallback
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            from langchain_core.documents import Document
            return Document(content, metadata={"source": str(file_path)})
        except Exception as e:
            logger.error(f"Failed to load {file_path}: {e}")
            return None


class KnowledgeBaseManager:
    """Manages vector store operations."""

    def __init__(self, persist_dir: str = None, rebuild: bool = False):
        self.kb_dir = self._find_kb_dir()
        self.persist_dir = persist_dir or str(settings.CHROMA_PERSIST_DIR)
        self.rebuild = rebuild

        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=settings.GOOGLE_API_KEY
        )

        self.settings = Settings(anonymized_telemetry=False, is_persistent=True)
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        self.store = self._init_store()

    def _find_kb_dir(self) -> Path:
        """Find knowledge base directory."""
        base = Path(__file__).parent.parent.parent
        kb_dir = base / "knowledge_base"

        if not kb_dir.exists() and hasattr(settings, 'KNOWLEDGE_BASE_DIR'):
            kb_dir = Path(settings.KNOWLEDGE_BASE_DIR)

        if not kb_dir.exists():
            kb_dir = Path.cwd() / "knowledge_base"

        return kb_dir

    def _init_store(self) -> Chroma:
        """Initialize or load vector store."""
        if not self.rebuild and os.path.exists(self.persist_dir) and os.listdir(self.persist_dir):
            logger.info("Loading existing store")
            return self._load_store()

        logger.info("Building new store")
        return self._build_store()

    def _load_store(self) -> Chroma:
        """Load existing store."""
        return Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embeddings,
            collection_name="support_kb",
            client_settings=self.settings
        )

    def _build_store(self) -> Chroma:
        """Build store from documents."""
        documents = DocumentLoader.load(self.kb_dir)

        if not documents:
            logger.warning("No documents found")
            return self._empty_store()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = splitter.split_documents(documents)

        logger.info(f"Created store with {len(chunks)} chunks")

        return Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_dir,
            collection_name="support_kb",
            client_settings=self.settings
        )

    def _empty_store(self) -> Chroma:
        """Create empty store."""
        return Chroma(
            embedding_function=self.embeddings,
            persist_directory=self.persist_dir,
            collection_name="support_kb",
            client_settings=self.settings
        )

    def search(self, query: str, k: int = 10, return_k: int = 5) -> List[SearchResult]:
        """Search and rerank documents."""
        if not query:
            return []

        try:
            # Initial search
            results = self.store.similarity_search_with_relevance_scores(query, k=k)
            if not results:
                return []

            # Rerank
            reranked = self._rerank(query, results)

            # Format results
            return [
                SearchResult(
                    content=doc.page_content,
                    metadata=doc.metadata,
                    score=score,
                    source=doc.metadata.get("source", "unknown")
                )
                for doc, score in reranked[:return_k]
            ]

        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []

    def _rerank(self, query: str, results: List) -> List:
        """Rerank with cross-encoder."""
        pairs = [[query, doc.page_content] for doc, _ in results]
        scores = self.reranker.predict(pairs)

        reranked = []
        for i, (doc, _) in enumerate(results):
            reranked.append((doc, float(scores[i])))

        return sorted(reranked, key=lambda x: x[1], reverse=True)


class KBAgent(SupportAgent):
    """Knowledge Base Agent with RAG."""

    agent_name = "kb"

    # Context reordering indices
    ORDER = [0, 4, 2, 3, 1]

    # Uncertainty indicators
    UNCERTAIN = ["don't have", "not found", "cannot find", "no information", "i'm not sure"]

    def __init__(self, kb_manager: KnowledgeBaseManager = None, llm=None):
        self.kb = kb_manager or KnowledgeBaseManager()
        self.llm = llm or ChatGoogleGenerativeAI(
            model=settings.CHAT_MODEL,
            temperature=0.3
        )

    @monitor_agent_execution("kb")
    @with_agent_error_handling(max_retries=2)
    def execute(self, state: ConversationState) -> KBAgentUpdate:
        """Execute RAG pipeline."""
        query = state.get("customer_query", "").strip()

        if not query:
            return self._empty_response()

        start = datetime.now()
        results = self.kb.search(query)

        if not results:
            return self._no_results_response(query, start)

        try:
            answer = self._synthesize(query, results)
            confidence = self._confidence(results, answer)
        except Exception as e:
            logger.error(f"Synthesis failed: {e}")
            answer = self._fallback_answer(results)
            confidence = 0.5

        duration = int((datetime.now() - start).total_seconds() * 1000)

        return KBAgentUpdate(
            last_agent=self.agent_name,
            timestamp=datetime.now().isoformat(),
            kb_answer=answer,
            kb_confidence=min(1.0, max(0.0, confidence)),
            kb_sources=self._sources(results),
            kb_search_time_ms=duration,
            search_query=query[:200],
            result_count=len(results)
        )

    def _synthesize(self, query: str, results: List[SearchResult]) -> str:
        """Synthesize answer with reordered context."""
        ordered = []
        for idx in self.ORDER:
            if idx < len(results):
                ordered.append(results[idx])

        context = "\n\n---\n\n".join([
            f"[Source: {r.filename}]\n{r.content}" for r in ordered
        ])

        prompt = f"Answer using ONLY documentation:\n\n{context}\n\nQuestion: {query}\n\nAnswer:"
        response = self.llm.invoke(prompt)

        return response.content.strip() or "Could not synthesize answer."

    def _confidence(self, results: List[SearchResult], answer: str) -> float:
        """Calculate confidence score."""
        if not results:
            return 0.0

        score = results[0].score
        normalized = 1 / (1 + math.exp(-score))

        if any(phrase in answer.lower() for phrase in self.UNCERTAIN):
            normalized *= 0.4

        return normalized

    def _fallback_answer(self, results: List[SearchResult]) -> str:
        """Fallback answer if synthesis fails."""
        if not results:
            return "No relevant documentation found."

        return f"Documentation snippet: {results[0].content}"

    def _sources(self, results: List[SearchResult]) -> List[str]:
        """Extract source filenames."""
        sources = set()
        for r in results:
            if r.source != "unknown":
                sources.add(r.filename)
        return list(sources)[:5]

    def _empty_response(self) -> KBAgentUpdate:
        """Response for empty query."""
        return KBAgentUpdate(
            last_agent=self.agent_name,
            timestamp=datetime.now().isoformat(),
            kb_answer="",
            kb_confidence=0.0,
            kb_sources=[],
            kb_search_time_ms=0,
            search_query="",
            result_count=0
        )

    def _no_results_response(self, query: str, start: datetime) -> KBAgentUpdate:
        """Response when no results found."""
        duration = int((datetime.now() - start).total_seconds() * 1000)

        return KBAgentUpdate(
            last_agent=self.agent_name,
            timestamp=datetime.now().isoformat(),
            kb_answer="No relevant documentation found.",
            kb_confidence=0.0,
            kb_sources=[],
            kb_search_time_ms=duration,
            search_query=query[:200],
            result_count=0
        )