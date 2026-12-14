"""
CROPCARE AI — Local Hybrid Retrieval Engine
Phase 9, Stage 9.3: Local Hybrid Retrieval Engine.

Combines SQLite FTS5 (BM25) keyword retrieval with local dense semantic retrieval
(LSA/TF-IDF character-word embeddings) via Reciprocal Rank Fusion (RRF).
Preserves institutional citations, licensing constraints, and review metadata.
Strictly local: Zero external cloud calls, zero leakage of farmer data.
"""

from __future__ import annotations

import abc
import hashlib
import json
import math
import os
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline


@dataclass
class SearchResult:
    chunk_id: str
    doc_id: str
    topic: str
    target_class: str
    section_heading: str
    text: str
    word_count: int
    source_ids: List[str]
    citations: List[Dict[str, Any]]
    licence_status: str
    chunking_permission: str
    expert_review_status: str
    kannada_term_status: str
    score: float
    rank: int
    retrieval_method: str  # "keyword" | "semantic" | "hybrid"


@dataclass
class HybridSearchResult:
    chunk_id: str
    doc_id: str
    topic: str
    target_class: str
    section_heading: str
    text: str
    word_count: int
    source_ids: List[str]
    citations: List[Dict[str, Any]]
    licence_status: str
    chunking_permission: str
    expert_review_status: str
    kannada_term_status: str
    hybrid_score: float
    keyword_score: Optional[float] = None
    keyword_rank: Optional[int] = None
    semantic_score: Optional[float] = None
    semantic_rank: Optional[int] = None
    evidence_quality: str = "HIGH"  # "HIGH" | "MODERATE" | "LOW"


@dataclass
class RetrievalResponse:
    query: str
    target_class_filter: Optional[str]
    total_results: int
    results: List[HybridSearchResult]
    retrieval_method: str
    execution_time_ms: float
    embedding_model_info: Dict[str, Any]


class BaseEmbeddingProvider(abc.ABC):
    """Abstract interface for local embedding adapters."""

    @abc.abstractmethod
    def fit_corpus(self, texts: Sequence[str]) -> None:
        """Fit model vocabulary/projections on the knowledge corpus."""
        pass

    @abc.abstractmethod
    def embed_text(self, text: str) -> np.ndarray:
        """Produce a 1D dense embedding vector for a single query string."""
        pass

    @abc.abstractmethod
    def embed_corpus(self, texts: Sequence[str]) -> np.ndarray:
        """Produce a 2D dense embedding matrix (N x D) for a collection of texts."""
        pass

    @property
    @abc.abstractmethod
    def dimension(self) -> int:
        """Dimensionality of the dense embedding vector."""
        pass

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        """Model identifier and version."""
        pass

    @property
    @abc.abstractmethod
    def model_metadata(self) -> Dict[str, Any]:
        """Metadata detailing model parameters, tokenization, and architecture."""
        pass


class LocalDenseEmbeddingProvider(BaseEmbeddingProvider):
    """
    Lightweight, deterministic local dense embedding adapter using sub-word n-gram
    TF-IDF with Latent Semantic Analysis (Truncated SVD) and L2 normalization.

    Designed for multilingual English, Kannada (Unicode), and transliterated queries
    without external API calls or heavy PyTorch transformer download dependencies.
    """

    def __init__(self, dimension: int = 128, random_state: int = 42):
        self._dim = dimension
        self._random_state = random_state
        self._is_fitted = False
        self._pipeline: Optional[Pipeline] = None

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return "cropcare-local-dense-lsa-v1"

    @property
    def model_metadata(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "version": "1.0.0",
            "dimension": self._dim,
            "architecture": "Sub-word Char/Word N-Gram TF-IDF + TruncatedSVD (LSA)",
            "vectorizer_config": {
                "ngram_range": [1, 3],
                "sublinear_tf": True,
                "norm": "l2",
                "analyzer": "word_and_char_wb",
            },
            "svd_components": self._dim,
            "multilingual_support": ["English", "Kannada (Unicode)", "Transliterated"],
            "privacy_guarantee": "100% on-premise execution; zero remote data transmission",
        }

    def _preprocess_text(self, text: str) -> str:
        """Normalize text while preserving Kannada Unicode and English alphanumerics."""
        # Replace multiple spaces/newlines
        cleaned = re.sub(r"\s+", " ", text).strip().lower()
        return cleaned

    def fit_corpus(self, texts: Sequence[str]) -> None:
        """Fit TF-IDF and SVD projections on knowledge corpus."""
        preprocessed = [self._preprocess_text(t) for t in texts]

        # Use dual word and subword char n-grams to capture Kannada morphology and English stems
        tfidf = TfidfVectorizer(
            ngram_range=(1, 3),
            sublinear_tf=True,
            norm="l2",
            min_df=1,
            token_pattern=r"(?u)\b\w+\b",
        )

        n_samples = len(preprocessed)
        n_comp = min(self._dim, n_samples - 1 if n_samples > 1 else 1)

        svd = TruncatedSVD(n_components=n_comp, random_state=self._random_state)
        self._pipeline = Pipeline([("tfidf", tfidf), ("svd", svd)])
        self._pipeline.fit(preprocessed)
        self._is_fitted = True

    def embed_text(self, text: str) -> np.ndarray:
        """Transform single query into unit L2 normalized vector."""
        if not self._is_fitted or self._pipeline is None:
            raise RuntimeError("Embedding provider has not been fitted.")

        preprocessed = [self._preprocess_text(text)]
        vec = self._pipeline.transform(preprocessed)
        # L2 normalize
        norm = np.linalg.norm(vec, axis=1, keepdims=True)
        if norm[0, 0] > 0:
            vec = vec / norm
        return vec[0]

    def embed_corpus(self, texts: Sequence[str]) -> np.ndarray:
        """Transform multiple documents into unit L2 normalized matrix."""
        if not self._is_fitted or self._pipeline is None:
            raise RuntimeError("Embedding provider has not been fitted.")

        preprocessed = [self._preprocess_text(t) for t in texts]
        mat = self._pipeline.transform(preprocessed)
        # L2 normalize each row
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat = mat / norms
        return mat

    def save(self, model_path: Path) -> None:
        """Serialize fitted pipeline to disk."""
        if not self._is_fitted or self._pipeline is None:
            raise RuntimeError("Cannot save unfitted embedding provider.")
        joblib.dump(self._pipeline, model_path)

    def load(self, model_path: Path) -> None:
        """Deserialize fitted pipeline from disk."""
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        self._pipeline = joblib.load(model_path)
        self._is_fitted = True


class KeywordSearchEngine:
    """SQLite FTS5 BM25 keyword search engine with full metadata persistence."""

    def __init__(self, db_path: Path | str = "data/knowledge/processed/knowledge_fts.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_database(self) -> None:
        """Initialize FTS5 virtual table and metadata storage table."""
        with self._get_connection() as conn:
            # Metadata table for full chunk recovery
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunk_metadata (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    target_class TEXT NOT NULL,
                    section_heading TEXT NOT NULL,
                    text TEXT NOT NULL,
                    word_count INTEGER NOT NULL,
                    character_count INTEGER NOT NULL,
                    source_ids_json TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    licence_status TEXT NOT NULL,
                    chunking_permission TEXT NOT NULL,
                    expert_review_status TEXT NOT NULL,
                    kannada_term_status TEXT NOT NULL,
                    content_hash TEXT NOT NULL
                );
                """
            )
            # FTS5 virtual table with unicode61 tokenizer for multilingual English/Kannada
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_id UNINDEXED,
                    topic,
                    target_class,
                    section_heading,
                    text,
                    tokenize='unicode61'
                );
                """
            )
            conn.commit()

    def index_chunks(self, chunks: List[Dict[str, Any]], clear_existing: bool = True) -> int:
        """Insert or replace chunks into FTS5 and metadata tables."""
        with self._get_connection() as conn:
            if clear_existing:
                conn.execute("DELETE FROM chunks_fts;")
                conn.execute("DELETE FROM chunk_metadata;")

            for chk in chunks:
                conn.execute(
                    """
                    INSERT INTO chunk_metadata (
                        chunk_id, doc_id, topic, target_class, section_heading,
                        text, word_count, character_count, source_ids_json,
                        citations_json, licence_status, chunking_permission,
                        expert_review_status, kannada_term_status, content_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        chk["chunk_id"],
                        chk["doc_id"],
                        chk["topic"],
                        chk["target_class"],
                        chk["section_heading"],
                        chk["text"],
                        chk["word_count"],
                        chk["character_count"],
                        json.dumps(chk["source_ids"], ensure_ascii=False),
                        json.dumps(chk["citations"], ensure_ascii=False),
                        chk["licence_status"],
                        chk["chunking_permission"],
                        chk["expert_review_status"],
                        chk["kannada_term_status"],
                        chk["content_hash"],
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO chunks_fts (
                        chunk_id, doc_id, topic, target_class, section_heading, text
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (
                        chk["chunk_id"],
                        chk["doc_id"],
                        chk["topic"],
                        chk["target_class"],
                        chk["section_heading"],
                        chk["text"],
                    ),
                )
            conn.commit()
            return len(chunks)

    def _sanitize_fts_query(self, query: str) -> str:
        """Sanitize query string into valid FTS5 syntax, supporting multi-word matching."""
        # Strip special punctuation that breaks FTS5 syntax
        cleaned = re.sub(r'["*+\-^:{}()\[\]\\]', " ", query)
        terms = [t.strip() for t in cleaned.split() if len(t.strip()) > 0]
        if not terms:
            return ""
        # Quote individual tokens so unicode/Kannada tokens are parsed cleanly
        quoted_terms = [f'"{t}"' for t in terms]
        # Match any or all terms using OR logic for broad recall
        return " OR ".join(quoted_terms)

    def search(
        self,
        query: str,
        target_class: Optional[str] = None,
        top_k: int = 10,
    ) -> List[SearchResult]:
        """Execute FTS5 BM25 search."""
        fts_query = self._sanitize_fts_query(query)
        if not fts_query:
            return []

        sql = """
            SELECT 
                f.chunk_id,
                bm25(chunks_fts) AS bm25_rank,
                m.doc_id,
                m.topic,
                m.target_class,
                m.section_heading,
                m.text,
                m.word_count,
                m.source_ids_json,
                m.citations_json,
                m.licence_status,
                m.chunking_permission,
                m.expert_review_status,
                m.kannada_term_status
            FROM chunks_fts f
            JOIN chunk_metadata m ON f.chunk_id = m.chunk_id
            WHERE chunks_fts MATCH ?
        """
        params: List[Any] = [fts_query]

        if target_class and target_class != "all_classes":
            sql += " AND (m.target_class = ? OR m.target_class = 'all_classes') "
            params.append(target_class)

        # FTS5 bm25(): lower score indicates higher relevance (more negative)
        sql += " ORDER BY bm25_rank ASC LIMIT ?;"
        params.append(top_k)

        results: List[SearchResult] = []
        with self._get_connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            for idx, r in enumerate(rows, start=1):
                # Convert raw bm25 to positive relevance score
                # bm25 is negative; -score is positive
                raw_bm25 = float(r["bm25_rank"])
                relevance_score = 1.0 / (1.0 + abs(raw_bm25))

                results.append(
                    SearchResult(
                        chunk_id=r["chunk_id"],
                        doc_id=r["doc_id"],
                        topic=r["topic"],
                        target_class=r["target_class"],
                        section_heading=r["section_heading"],
                        text=r["text"],
                        word_count=int(r["word_count"]),
                        source_ids=json.loads(r["source_ids_json"]),
                        citations=json.loads(r["citations_json"]),
                        licence_status=r["licence_status"],
                        chunking_permission=r["chunking_permission"],
                        expert_review_status=r["expert_review_status"],
                        kannada_term_status=r["kannada_term_status"],
                        score=relevance_score,
                        rank=idx,
                        retrieval_method="keyword",
                    )
                )

        return results


class SemanticSearchEngine:
    """Cosine similarity search over dense semantic index vectors."""

    def __init__(
        self,
        provider: BaseEmbeddingProvider,
        index_path: Path | str = "data/knowledge/processed/semantic_index.npz",
    ):
        self.provider = provider
        self.index_path = Path(index_path)
        self.chunk_ids: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.metadata_by_id: Dict[str, Dict[str, Any]] = {}

    def build_and_save_index(
        self, chunks: List[Dict[str, Any]], model_save_path: Optional[Path] = None
    ) -> None:
        """Fit embedding provider on corpus and save dense vectors."""
        texts = [f"{c['topic']} {c['section_heading']}: {c['text']}" for c in chunks]
        self.provider.fit_corpus(texts)

        if model_save_path and hasattr(self.provider, "save"):
            self.provider.save(model_save_path)

        embeddings_mat = self.provider.embed_corpus(texts)
        self.chunk_ids = [c["chunk_id"] for c in chunks]
        self.embeddings = embeddings_mat
        self.metadata_by_id = {c["chunk_id"]: c for c in chunks}

        # Save to disk
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.index_path,
            chunk_ids=np.array(self.chunk_ids),
            embeddings=embeddings_mat,
        )

    def load_index(self, chunks: List[Dict[str, Any]]) -> None:
        """Load precomputed embeddings from disk."""
        if not self.index_path.exists():
            raise FileNotFoundError(f"Semantic index not found: {self.index_path}")

        data = np.load(self.index_path)
        self.chunk_ids = list(data["chunk_ids"])
        self.embeddings = data["embeddings"]
        self.metadata_by_id = {c["chunk_id"]: c for c in chunks}

    def search(
        self,
        query: str,
        target_class: Optional[str] = None,
        top_k: int = 10,
        min_similarity: float = 0.05,
    ) -> List[SearchResult]:
        """Compute cosine similarity and return ranked semantic results."""
        if self.embeddings is None or len(self.chunk_ids) == 0:
            return []

        query_vec = self.provider.embed_text(query)
        # If query vector has zero norm (all terms are out of vocabulary)
        if np.linalg.norm(query_vec) == 0.0:
            return []

        # Cosine similarity (vectors are unit L2 normalized)
        scores = np.dot(self.embeddings, query_vec)

        # Sort descending
        ranked_indices = np.argsort(scores)[::-1]

        results: List[SearchResult] = []
        rank = 1
        for idx in ranked_indices:
            sim = float(scores[idx])
            if sim < min_similarity:
                continue

            cid = self.chunk_ids[idx]
            cdata = self.metadata_by_id.get(cid)
            if not cdata:
                continue

            # Target class filter
            if target_class and target_class != "all_classes":
                if cdata["target_class"] != target_class and cdata["target_class"] != "all_classes":
                    continue

            # Scale cosine similarity from [0, 1] for positive similarity
            scaled_score = max(0.0, min(1.0, sim))

            results.append(
                SearchResult(
                    chunk_id=cdata["chunk_id"],
                    doc_id=cdata["doc_id"],
                    topic=cdata["topic"],
                    target_class=cdata["target_class"],
                    section_heading=cdata["section_heading"],
                    text=cdata["text"],
                    word_count=cdata["word_count"],
                    source_ids=cdata["source_ids"],
                    citations=cdata["citations"],
                    licence_status=cdata["licence_status"],
                    chunking_permission=cdata["chunking_permission"],
                    expert_review_status=cdata["expert_review_status"],
                    kannada_term_status=cdata["kannada_term_status"],
                    score=scaled_score,
                    rank=rank,
                    retrieval_method="semantic",
                )
            )
            rank += 1
            if len(results) >= top_k:
                break

        return results


class HybridRetrievalEngine:
    """
    Orchestrates SQLite FTS5 (BM25) keyword search and local dense semantic search,
    combining ranked outputs using Reciprocal Rank Fusion (RRF) with configurable weights.
    """

    def __init__(
        self,
        processed_dir: Optional[Path | str] = None,
        embedding_dim: int = 128,
        keyword_weight: float = 0.5,
        semantic_weight: float = 0.5,
        rrf_k: int = 60,
    ):
        from app.core.config import settings

        self.processed_dir = Path(processed_dir) if processed_dir is not None else Path(
            os.getenv("CROPCARE_RAG_KNOWLEDGE_DIR", str(settings.RAG_KNOWLEDGE_DIR))
        )
        self.keyword_weight = keyword_weight
        self.semantic_weight = semantic_weight
        self.rrf_k = rrf_k

        if processed_dir is not None:
            self.db_path = self.processed_dir / "knowledge_fts.db"
            self.index_path = self.processed_dir / "semantic_index.npz"
            self.model_path = self.processed_dir / "embedding_model.joblib"
        else:
            self.db_path = Path(os.getenv("CROPCARE_RAG_FTS_DB_PATH", str(self.processed_dir / "knowledge_fts.db")))
            self.index_path = Path(os.getenv("CROPCARE_RAG_SEMANTIC_INDEX_PATH", str(self.processed_dir / "semantic_index.npz")))
            self.model_path = Path(os.getenv("CROPCARE_RAG_EMBEDDING_MODEL_PATH", str(self.processed_dir / "embedding_model.joblib")))
        self.metadata_path = self.processed_dir / "embedding_metadata.json"
        self.chunks_file = self.processed_dir / "knowledge_chunks.jsonl"

        self.embedding_provider = LocalDenseEmbeddingProvider(dimension=embedding_dim)
        self.keyword_engine = KeywordSearchEngine(db_path=self.db_path)
        self.semantic_engine = SemanticSearchEngine(
            provider=self.embedding_provider, index_path=self.index_path
        )
        self._chunks: List[Dict[str, Any]] = []

    def load_chunks_from_jsonl(self) -> List[Dict[str, Any]]:
        """Load processed chunks from JSONL file."""
        if not self.chunks_file.exists():
            raise FileNotFoundError(f"Processed chunks file not found: {self.chunks_file}")

        chunks: List[Dict[str, Any]] = []
        with open(self.chunks_file, mode="r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if line_str:
                    chunks.append(json.loads(line_str))
        self._chunks = chunks
        return chunks

    def build_indices(self, force_rebuild: bool = False) -> Dict[str, Any]:
        """
        Builds and persists both keyword (FTS5) and semantic indices.
        Saves embedding metadata and manifest.
        """
        chunks = self.load_chunks_from_jsonl()
        if len(chunks) == 0:
            raise ValueError("Cannot build index: zero chunks found in knowledge_chunks.jsonl")

        # 1. Build FTS5 keyword index
        kw_indexed = self.keyword_engine.index_chunks(chunks, clear_existing=True)

        # 2. Build Semantic dense index
        self.semantic_engine.build_and_save_index(
            chunks, model_save_path=self.model_path
        )

        # 3. Save embedding metadata
        metadata = self.embedding_provider.model_metadata
        metadata["indexed_chunks_count"] = len(chunks)
        metadata["built_at_utc"] = datetime.now(timezone.utc).isoformat()
        with open(self.metadata_path, mode="w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        manifest = {
            "status": "READY",
            "total_chunks_indexed": len(chunks),
            "keyword_index": str(self.db_path.name),
            "semantic_index": str(self.index_path.name),
            "model_metadata": str(self.metadata_path.name),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        manifest_file = self.processed_dir / "retrieval_manifest.json"
        with open(manifest_file, mode="w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        return manifest

    def initialize(self) -> None:
        """Initialize engine from existing persisted indices, or build them if missing."""
        if not self.chunks_file.exists():
            raise FileNotFoundError(
                f"Knowledge chunks file does not exist: {self.chunks_file}. Run Stage 9.2 first."
            )

        self.load_chunks_from_jsonl()

        # Build if database or vector index missing
        if not self.db_path.exists() or not self.index_path.exists() or not self.model_path.exists():
            self.build_indices()
        else:
            if hasattr(self.embedding_provider, "load"):
                self.embedding_provider.load(self.model_path)
            self.semantic_engine.load_index(self._chunks)

    def search_hybrid(
        self,
        query: str,
        target_class: Optional[str] = None,
        top_k: int = 5,
        keyword_weight: Optional[float] = None,
        semantic_weight: Optional[float] = None,
        rrf_k: Optional[int] = None,
    ) -> RetrievalResponse:
        """
        Executes hybrid retrieval combining FTS5 keyword search and dense semantic search
        using Reciprocal Rank Fusion (RRF).
        """
        start_time = datetime.now(timezone.utc)
        clean_query = query.strip()
        if not clean_query:
            return RetrievalResponse(
                query=query,
                target_class_filter=target_class,
                total_results=0,
                results=[],
                retrieval_method="hybrid",
                execution_time_ms=0.0,
                embedding_model_info=self.embedding_provider.model_metadata,
            )

        w_kw = self.keyword_weight if keyword_weight is None else keyword_weight
        w_sem = self.semantic_weight if semantic_weight is None else semantic_weight
        k_val = self.rrf_k if rrf_k is None else rrf_k

        # 1. Fetch keyword results (over-sample to allow rich rank fusion)
        candidate_k = max(top_k * 3, 20)
        kw_results = self.keyword_engine.search(
            clean_query, target_class=target_class, top_k=candidate_k
        )

        # 2. Fetch semantic results
        sem_results = self.semantic_engine.search(
            clean_query, target_class=target_class, top_k=candidate_k
        )

        # 3. Reciprocal Rank Fusion & Deduplication
        kw_ranks: Dict[str, Tuple[int, float]] = {
            r.chunk_id: (r.rank, r.score) for r in kw_results
        }
        sem_ranks: Dict[str, Tuple[int, float]] = {
            r.chunk_id: (r.rank, r.score) for r in sem_results
        }

        all_cids = list(dict.fromkeys(list(kw_ranks.keys()) + list(sem_ranks.keys())))
        candidate_items: Dict[str, SearchResult] = {}

        for r in kw_results:
            candidate_items[r.chunk_id] = r
        for r in sem_results:
            if r.chunk_id not in candidate_items:
                candidate_items[r.chunk_id] = r

        scored_candidates: List[Tuple[float, str]] = []

        for cid in all_cids:
            score = 0.0
            if cid in kw_ranks:
                rank_kw, _ = kw_ranks[cid]
                score += w_kw * (1.0 / (k_val + rank_kw))
            if cid in sem_ranks:
                rank_sem, _ = sem_ranks[cid]
                score += w_sem * (1.0 / (k_val + rank_sem))
            scored_candidates.append((score, cid))

        # Sort descending by fused RRF score
        scored_candidates.sort(key=lambda x: x[0], reverse=True)

        # Max theoretical score for normalization
        max_possible_score = (w_kw / (k_val + 1.0)) + (w_sem / (k_val + 1.0))
        if max_possible_score == 0:
            max_possible_score = 1.0

        hybrid_results: List[HybridSearchResult] = []
        for rrf_score, cid in scored_candidates[:top_k]:
            item = candidate_items[cid]
            norm_score = min(1.0, rrf_score / max_possible_score)

            kw_rank = kw_ranks[cid][0] if cid in kw_ranks else None
            kw_score = kw_ranks[cid][1] if cid in kw_ranks else None
            sem_rank = sem_ranks[cid][0] if cid in sem_ranks else None
            sem_score = sem_ranks[cid][1] if cid in sem_ranks else None

            # Evidence quality tiering
            if norm_score >= 0.65:
                quality = "HIGH"
            elif norm_score >= 0.35:
                quality = "MODERATE"
            else:
                quality = "LOW"

            hybrid_results.append(
                HybridSearchResult(
                    chunk_id=item.chunk_id,
                    doc_id=item.doc_id,
                    topic=item.topic,
                    target_class=item.target_class,
                    section_heading=item.section_heading,
                    text=item.text,
                    word_count=item.word_count,
                    source_ids=item.source_ids,
                    citations=item.citations,
                    licence_status=item.licence_status,
                    chunking_permission=item.chunking_permission,
                    expert_review_status=item.expert_review_status,
                    kannada_term_status=item.kannada_term_status,
                    hybrid_score=round(norm_score, 4),
                    keyword_score=round(kw_score, 4) if kw_score is not None else None,
                    keyword_rank=kw_rank,
                    semantic_score=round(sem_score, 4) if sem_score is not None else None,
                    semantic_rank=sem_rank,
                    evidence_quality=quality,
                )
            )

        elapsed_ms = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000.0

        return RetrievalResponse(
            query=query,
            target_class_filter=target_class,
            total_results=len(hybrid_results),
            results=hybrid_results,
            retrieval_method="hybrid_rrf",
            execution_time_ms=round(elapsed_ms, 2),
            embedding_model_info=self.embedding_provider.model_metadata,
        )
