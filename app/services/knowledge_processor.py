"""
CROPCARE AI — Knowledge Base Document Processor & Validation Service
Phase 9, Stage 9.2: Document Processing & Knowledge Base Structuring.

This module parses curated Markdown documents, validates metadata against
the official source registry, slices text into topic-isolated chunks (250-400 words
with ~50-word overlap), enforces licensing and chemical safety restrictions,
and serializes processed chunks into JSONL format.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml


@dataclass
class SourceReference:
    id: str
    title: str
    org: str
    year: int
    url: str


@dataclass
class CuratedDocument:
    id: str
    topic: str
    target_class: str
    sources: List[SourceReference]
    licensing_restriction: str
    chunking_permission: str
    expert_review_status: str
    kannada_term_status: str
    raw_markdown: str
    body_markdown: str
    file_path: Path


@dataclass
class KnowledgeChunk:
    chunk_id: str
    doc_id: str
    topic: str
    target_class: str
    section_heading: str
    text: str
    word_count: int
    character_count: int
    source_ids: List[str]
    citations: List[Dict[str, Any]]
    licence_status: str
    chunking_permission: str
    expert_review_status: str
    kannada_term_status: str
    content_hash: str


@dataclass
class ValidationReport:
    is_valid: bool
    documents_scanned: int
    chunks_generated: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    verified_sources: List[str] = field(default_factory=list)
    missing_sources: List[str] = field(default_factory=list)
    duplicate_chunks: List[str] = field(default_factory=list)
    prohibited_chunks: List[str] = field(default_factory=list)


class KnowledgeProcessor:
    """Processes curated Markdown knowledge documents into validated JSONL chunks."""

    def __init__(
        self,
        curated_dir: Path | str = "data/knowledge/curated",
        processed_dir: Path | str = "data/knowledge/processed",
        registry_path: Path | str = "data/knowledge/source_registry.csv",
        target_chunk_words: int = 300,
        min_chunk_words: int = 150,
        max_chunk_words: int = 450,
        chunk_overlap_words: int = 50,
    ):
        self.curated_dir = Path(curated_dir)
        self.processed_dir = Path(processed_dir)
        self.registry_path = Path(registry_path)
        self.target_chunk_words = target_chunk_words
        self.min_chunk_words = min_chunk_words
        self.max_chunk_words = max_chunk_words
        self.chunk_overlap_words = chunk_overlap_words

        # Banned agrochemicals per CIBRC / WHO Class-Ia/Ib
        self.banned_chemicals = {
            "monocrotophos",
            "endosulfan",
            "methyl parathion",
            "phorate",
            "carbofuran",
            "ddt",
            "aldrin",
            "dieldrin",
        }

    def load_source_registry(self) -> Dict[str, Dict[str, str]]:
        """Load registered institutional sources from CSV."""
        if not self.registry_path.exists():
            raise FileNotFoundError(f"Source registry not found: {self.registry_path}")

        sources: Dict[str, Dict[str, str]] = {}
        with open(self.registry_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                source_id = row.get("source_id", "").strip()
                if source_id:
                    sources[source_id] = row
        return sources

    def parse_curated_document(self, file_path: Path) -> CuratedDocument:
        """Parse frontmatter and body from a single curated Markdown file."""
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        raw_content = file_path.read_text(encoding="utf-8")
        if not raw_content.strip():
            raise ValueError(f"Empty document detected: {file_path.name}")

        # Extract YAML frontmatter
        fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw_content, re.DOTALL)
        if not fm_match:
            raise ValueError(f"Document missing valid YAML frontmatter: {file_path.name}")

        frontmatter_raw = fm_match.group(1)
        body = fm_match.group(2).strip()

        try:
            metadata = yaml.safe_load(frontmatter_raw) or {}
        except Exception as e:
            raise ValueError(f"Error parsing YAML in {file_path.name}: {e}")

        required_keys = [
            "id",
            "topic",
            "target_class",
            "sources",
            "licensing_restriction",
            "chunking_permission",
            "expert_review_status",
            "kannada_term_status",
        ]
        for key in required_keys:
            if key not in metadata or not metadata[key]:
                raise ValueError(f"Missing required metadata field '{key}' in {file_path.name}")

        sources_list: List[SourceReference] = []
        raw_sources = metadata.get("sources", [])
        if not isinstance(raw_sources, list) or len(raw_sources) == 0:
            raise ValueError(f"Sources must be a non-empty list in {file_path.name}")

        for s in raw_sources:
            if not isinstance(s, dict) or "id" not in s:
                raise ValueError(f"Invalid source entry in {file_path.name}: {s}")
            sources_list.append(
                SourceReference(
                    id=str(s.get("id", "")).strip(),
                    title=str(s.get("title", "")).strip(),
                    org=str(s.get("org", "")).strip(),
                    year=int(s.get("year", 0)),
                    url=str(s.get("url", "")).strip(),
                )
            )

        return CuratedDocument(
            id=str(metadata["id"]).strip(),
            topic=str(metadata["topic"]).strip(),
            target_class=str(metadata["target_class"]).strip(),
            sources=sources_list,
            licensing_restriction=str(metadata["licensing_restriction"]).strip(),
            chunking_permission=str(metadata["chunking_permission"]).strip(),
            expert_review_status=str(metadata["expert_review_status"]).strip(),
            kannada_term_status=str(metadata["kannada_term_status"]).strip(),
            raw_markdown=raw_content,
            body_markdown=body,
            file_path=file_path,
        )

    def load_all_curated_documents(self) -> List[CuratedDocument]:
        """Load and parse all curated Markdown files in the curated directory."""
        if not self.curated_dir.exists():
            raise FileNotFoundError(f"Curated directory does not exist: {self.curated_dir}")

        docs: List[CuratedDocument] = []
        md_files = sorted(self.curated_dir.glob("*.md"))
        for f in md_files:
            docs.append(self.parse_curated_document(f))
        return docs

    def split_into_sections(self, body_markdown: str) -> List[Tuple[str, str]]:
        """
        Split markdown body by H2 or H1 headers while preserving heading titles.
        Returns a list of (heading, content) tuples.
        """
        sections: List[Tuple[str, str]] = []
        pattern = r"(^#{1,2}\s+[^\n]+)"
        tokens = re.split(pattern, body_markdown, flags=re.MULTILINE)

        if not tokens:
            return [("Overview", body_markdown)]

        # If there's text before the first heading
        first_token = tokens[0].strip()
        current_heading = "Overview"
        if first_token:
            sections.append((current_heading, first_token))

        idx = 1
        while idx < len(tokens):
            heading = tokens[idx].strip().lstrip("#").strip()
            content = tokens[idx + 1].strip() if idx + 1 < len(tokens) else ""
            if content:
                sections.append((heading, content))
            idx += 2

        return sections

    def chunk_section_text(self, heading: str, text: str) -> List[Tuple[str, str]]:
        """
        Slice a section's text into chunks of target size (250-400 words) with overlap (~50 words).
        Returns a list of (heading, chunk_text) tuples.
        """
        words = text.split()
        if len(words) <= self.max_chunk_words:
            # Section fits neatly in a single chunk
            return [(heading, text)]

        chunks: List[Tuple[str, str]] = []
        start = 0
        total_words = len(words)

        while start < total_words:
            end = min(start + self.target_chunk_words, total_words)
            chunk_words = words[start:end]
            chunk_str = " ".join(chunk_words)
            chunks.append((heading, chunk_str))

            if end == total_words:
                break

            # Slide by (target - overlap)
            step = max(self.target_chunk_words - self.chunk_overlap_words, 50)
            start += step

        return chunks

    def process_document(self, doc: CuratedDocument) -> List[KnowledgeChunk]:
        """Chunk a curated document, preserving metadata and citations."""
        # Enforce licensing restriction
        if "CHUNK_PERMITTED: NO" in doc.chunking_permission:
            raise PermissionError(
                f"Document {doc.id} ({doc.file_path.name}) is restricted: {doc.chunking_permission}"
            )

        sections = self.split_into_sections(doc.body_markdown)
        raw_chunks: List[Tuple[str, str]] = []

        for heading, section_text in sections:
            # Do not chunk empty or trivial sections
            if not section_text.strip():
                continue
            section_chunks = self.chunk_section_text(heading, section_text)
            raw_chunks.extend(section_chunks)

        citations = [
            {
                "id": s.id,
                "title": s.title,
                "org": s.org,
                "year": s.year,
                "url": s.url,
            }
            for s in doc.sources
        ]
        source_ids = [s.id for s in doc.sources]

        knowledge_chunks: List[KnowledgeChunk] = []
        for i, (heading, chunk_text) in enumerate(raw_chunks, start=1):
            words = chunk_text.split()
            word_count = len(words)
            char_count = len(chunk_text)
            content_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()

            chunk = KnowledgeChunk(
                chunk_id=f"{doc.id}_CHK_{i:03d}",
                doc_id=doc.id,
                topic=doc.topic,
                target_class=doc.target_class,
                section_heading=heading,
                text=chunk_text,
                word_count=word_count,
                character_count=char_count,
                source_ids=source_ids,
                citations=citations,
                licence_status=doc.licensing_restriction,
                chunking_permission=doc.chunking_permission,
                expert_review_status=doc.expert_review_status,
                kannada_term_status=doc.kannada_term_status,
                content_hash=content_hash,
            )
            knowledge_chunks.append(chunk)

        return knowledge_chunks

    def validate_knowledge_base(
        self, docs: List[CuratedDocument], chunks: List[KnowledgeChunk]
    ) -> ValidationReport:
        """Run comprehensive validation across documents, chunks, registry, and chemical safety."""
        report = ValidationReport(
            is_valid=True,
            documents_scanned=len(docs),
            chunks_generated=len(chunks),
        )

        # 1. Verify against source registry
        registry = self.load_source_registry()
        referenced_source_ids: Set[str] = set()

        for doc in docs:
            for s in doc.sources:
                referenced_source_ids.add(s.id)
                if s.id not in registry:
                    report.errors.append(
                        f"Doc {doc.id} references unregistered source ID: '{s.id}'"
                    )
                    report.missing_sources.append(s.id)
                    report.is_valid = False
                else:
                    if s.id not in report.verified_sources:
                        report.verified_sources.append(s.id)

        # 2. Check for duplicate chunks
        seen_hashes: Dict[str, str] = {}
        for chk in chunks:
            if chk.content_hash in seen_hashes:
                prev_id = seen_hashes[chk.content_hash]
                report.errors.append(
                    f"Duplicate chunk content detected: {chk.chunk_id} duplicates {prev_id}"
                )
                report.duplicate_chunks.append(chk.chunk_id)
                report.is_valid = False
            else:
                seen_hashes[chk.content_hash] = chk.chunk_id

        # 3. Check for prohibited commercial text ingestion
        for chk in chunks:
            if "SRC-APS-COMP-01" in chk.source_ids and chk.chunking_permission != "SYNTHETIC_SUMMARY_ONLY":
                report.errors.append(
                    f"Chunk {chk.chunk_id} violates copyright restriction for SRC-APS-COMP-01"
                )
                report.prohibited_chunks.append(chk.chunk_id)
                report.is_valid = False

        # 4. Chemical Safety Guardrail Checks
        for chk in chunks:
            lower_text = chk.text.lower()

            # Check for banned chemicals
            for banned in self.banned_chemicals:
                if banned in lower_text:
                    # Allow mention only if explicitly contextualized as banned/prohibited/illegal
                    is_prohibition_context = bool(
                        re.search(
                            rf"(banned|illegal|prohibited|unapproved|never|avoid)[^.\n]*?\b{banned}\b",
                            lower_text,
                        )
                        or re.search(
                            rf"\b{banned}\b[^.\n]*?(banned|illegal|prohibited|unapproved|never|toxic)",
                            lower_text,
                        )
                    )
                    if not is_prohibition_context:
                        report.errors.append(
                            f"Chemical safety violation: Banned pesticide '{banned}' found in {chk.chunk_id}"
                        )
                        report.is_valid = False

            # Check for unvetted antibiotic instructions
            if "streptocycline" in lower_text or "streptomycin" in lower_text:
                # Must contain the mandatory restriction warning
                if "regulatory restriction" not in lower_text and "prescription" not in lower_text:
                    report.errors.append(
                        f"Antibiotic safety violation: Direct antibiotic advice without regulatory/prescription warning in {chk.chunk_id}"
                    )
                    report.is_valid = False

            # Check specifically for unapproved high Difenoconazole dosage associated directly with Difenoconazole
            high_difenoconazole = bool(
                re.search(r"difenoconazole[^\n\.,;]*?\b(1\.0|1)\s*ml\b", lower_text)
                or re.search(r"\b(1\.0|1)\s*ml\b[^\n\.,;]*?difenoconazole", lower_text)
            )
            if high_difenoconazole:
                report.errors.append(
                    f"Chemical dosage violation: High Difenoconazole dose (1.0 mL/L) directly associated with Difenoconazole found in {chk.chunk_id} (must be 0.5 mL/L)"
                )
                report.is_valid = False

        return report

    def process_and_save(self) -> Tuple[List[KnowledgeChunk], ValidationReport]:
        """
        Executes end-to-end processing: load, chunk, validate, and serialize to JSONL.
        """
        docs = self.load_all_curated_documents()
        all_chunks: List[KnowledgeChunk] = []

        for doc in docs:
            doc_chunks = self.process_document(doc)
            all_chunks.extend(doc_chunks)

        validation_report = self.validate_knowledge_base(docs, all_chunks)

        if not validation_report.is_valid:
            error_msg = "; ".join(validation_report.errors)
            raise ValueError(f"Knowledge base validation failed: {error_msg}")

        # Ensure processed directory exists
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        output_file = self.processed_dir / "knowledge_chunks.jsonl"

        with open(output_file, mode="w", encoding="utf-8") as f:
            for chk in all_chunks:
                f.write(json.dumps(asdict(chk), ensure_ascii=False) + "\n")

        # Save manifest
        manifest_file = self.processed_dir / "processing_manifest.json"
        manifest_data = {
            "total_documents": len(docs),
            "total_chunks": len(all_chunks),
            "output_file": str(output_file.name),
            "verified_sources_count": len(validation_report.verified_sources),
            "target_classes_covered": list(sorted(set(d.target_class for d in docs))),
            "document_ids": [d.id for d in docs],
        }
        with open(manifest_file, mode="w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2, ensure_ascii=False)

        return all_chunks, validation_report
