"""
Unit and integration tests for CROPCARE AI Knowledge Processor
Phase 9, Stage 9.2: Document Processing & Knowledge Base Structuring.
"""

import json
from pathlib import Path
import pytest

from app.services.knowledge_processor import (
    CuratedDocument,
    KnowledgeChunk,
    KnowledgeProcessor,
    SourceReference,
    ValidationReport,
)


@pytest.fixture
def processor() -> KnowledgeProcessor:
    return KnowledgeProcessor(
        curated_dir="data/knowledge/curated",
        processed_dir="data/knowledge/processed",
        registry_path="data/knowledge/source_registry.csv",
    )


class TestKnowledgeProcessor:
    """Test suite verifying document processing, chunking, and validation guardrails."""

    def test_01_load_source_registry(self, processor: KnowledgeProcessor):
        """Verify source registry loads all 17 registered sources with required fields."""
        registry = processor.load_source_registry()
        assert len(registry) == 17
        assert "SRC-ICAR-IIHR-01" in registry
        assert "SRC-CIBRC-REG-01" in registry
        assert "SRC-UASD-KPP-01" in registry
        assert "SRC-APS-COMP-01" in registry

        # Verify columns exist
        sample = registry["SRC-CIBRC-REG-01"]
        assert "title" in sample
        assert "publishing_org" in sample
        assert "licence_status" in sample
        assert "chunking_permission" in sample

    def test_02_parse_all_curated_documents(self, processor: KnowledgeProcessor):
        """Verify all 10 curated Markdown documents parse with valid frontmatter."""
        docs = processor.load_all_curated_documents()
        assert len(docs) == 10

        doc_ids = [d.id for d in docs]
        assert "DOC-KB-001" in doc_ids  # Healthy
        assert "DOC-KB-002" in doc_ids  # Early blight
        assert "DOC-KB-003" in doc_ids  # Late blight
        assert "DOC-KB-004" in doc_ids  # Septoria
        assert "DOC-KB-005" in doc_ids  # Bacterial spot
        assert "DOC-KB-006" in doc_ids  # Irrigation & Microclimate
        assert "DOC-KB-007" in doc_ids  # Sanitation & Crop Rotation
        assert "DOC-KB-008" in doc_ids  # Pesticide Safety
        assert "DOC-KB-009" in doc_ids  # Progression Monitoring
        assert "DOC-KB-010" in doc_ids  # Kannada Terminology

        for doc in docs:
            assert doc.id.startswith("DOC-KB-")
            assert len(doc.topic) > 0
            assert len(doc.sources) > 0
            assert len(doc.body_markdown) > 200
            assert doc.licensing_restriction in [
                "SYNTHETIC_SUMMARY_ONLY",
                "PUBLIC_DOMAIN_AND_SYNTHETIC",
            ]

    def test_03_chunking_boundaries_and_metadata_preservation(
        self, processor: KnowledgeProcessor
    ):
        """Verify that document chunking preserves metadata and produces valid chunk structures."""
        doc = processor.parse_curated_document(
            processor.curated_dir / "tomato_early_blight.md"
        )
        chunks = processor.process_document(doc)

        assert len(chunks) >= 3
        for chk in chunks:
            assert chk.doc_id == "DOC-KB-002"
            assert chk.target_class == "tomato_early_blight"
            assert chk.topic == "Early Blight Pathology and Management"
            assert len(chk.source_ids) > 0
            assert "SRC-CIBRC-REG-01" in chk.source_ids
            assert len(chk.citations) == len(chk.source_ids)
            assert chk.word_count > 0
            assert chk.character_count > 0
            assert len(chk.content_hash) == 64  # SHA-256

    def test_04_topic_isolation_no_disease_mixing(self, processor: KnowledgeProcessor):
        """Verify that chunks maintain strict topic and disease class isolation."""
        docs = processor.load_all_curated_documents()
        for doc in docs:
            chunks = processor.process_document(doc)
            for chk in chunks:
                # Target class and doc_id must match the parent document
                assert chk.target_class == doc.target_class
                assert chk.doc_id == doc.id
                assert chk.topic == doc.topic

    def test_05_missing_source_id_detection(
        self, processor: KnowledgeProcessor, tmp_path: Path
    ):
        """Verify validator flags documents referencing non-existent source IDs."""
        bad_doc = CuratedDocument(
            id="DOC-KB-BAD",
            topic="Test Topic",
            target_class="tomato_healthy",
            sources=[
                SourceReference(
                    id="SRC-NON-EXISTENT-999",
                    title="Bogus Source",
                    org="Fake Org",
                    year=2024,
                    url="https://fake.org",
                )
            ],
            licensing_restriction="SYNTHETIC_SUMMARY_ONLY",
            chunking_permission="PERMITTED_AS_SYNTHETIC",
            expert_review_status="VERIFIED",
            kannada_term_status="INSTITUTIONALLY_DOCUMENTED",
            raw_markdown="test",
            body_markdown="## 1. Test Section\nSome valid text.",
            file_path=tmp_path / "bad.md",
        )
        chunks = processor.process_document(bad_doc)
        report = processor.validate_knowledge_base([bad_doc], chunks)

        assert not report.is_valid
        assert "SRC-NON-EXISTENT-999" in report.missing_sources
        assert any("unregistered source ID" in err for err in report.errors)

    def test_06_empty_document_detection(
        self, processor: KnowledgeProcessor, tmp_path: Path
    ):
        """Verify that attempting to parse an empty file raises ValueError."""
        empty_file = tmp_path / "empty.md"
        empty_file.write_text("   \n\n  ", encoding="utf-8")

        with pytest.raises(ValueError, match="Empty document detected"):
            processor.parse_curated_document(empty_file)

    def test_07_missing_metadata_detection(
        self, processor: KnowledgeProcessor, tmp_path: Path
    ):
        """Verify that missing required frontmatter keys raise ValueError."""
        missing_meta_file = tmp_path / "no_topic.md"
        missing_meta_file.write_text(
            "---\nid: DOC-KB-999\ntarget_class: tomato_healthy\n---\n## Body\nText",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Missing required metadata field"):
            processor.parse_curated_document(missing_meta_file)

    def test_08_duplicate_chunk_detection(self, processor: KnowledgeProcessor):
        """Verify that duplicate content across chunks is detected and invalidates report."""
        doc = processor.parse_curated_document(
            processor.curated_dir / "tomato_healthy.md"
        )
        chunks = processor.process_document(doc)

        # Force a duplicate chunk
        dup_chunk = KnowledgeChunk(
            chunk_id="DUP_CHUNK_001",
            doc_id=chunks[0].doc_id,
            topic=chunks[0].topic,
            target_class=chunks[0].target_class,
            section_heading="Duplicate",
            text=chunks[0].text,
            word_count=chunks[0].word_count,
            character_count=chunks[0].character_count,
            source_ids=chunks[0].source_ids,
            citations=chunks[0].citations,
            licence_status=chunks[0].licence_status,
            chunking_permission=chunks[0].chunking_permission,
            expert_review_status=chunks[0].expert_review_status,
            kannada_term_status=chunks[0].kannada_term_status,
            content_hash=chunks[0].content_hash,
        )
        test_chunks = list(chunks) + [dup_chunk]
        report = processor.validate_knowledge_base([doc], test_chunks)

        assert not report.is_valid
        assert "DUP_CHUNK_001" in report.duplicate_chunks
        assert any("Duplicate chunk content detected" in err for err in report.errors)

    def test_09_licensing_restriction_enforcement(
        self, processor: KnowledgeProcessor, tmp_path: Path
    ):
        """Verify that documents marked CHUNK_PERMITTED: NO raise PermissionError."""
        restricted_doc = CuratedDocument(
            id="DOC-KB-RESTRICTED",
            topic="Proprietary Content",
            target_class="tomato_late_blight",
            sources=[
                SourceReference(
                    id="SRC-APS-COMP-01",
                    title="APS Compendium",
                    org="APS Press",
                    year=2014,
                    url="https://aps.org",
                )
            ],
            licensing_restriction="PROPRIETARY_ALL_RIGHTS_RESERVED",
            chunking_permission="CHUNK_PERMITTED: NO (PROPRIETARY)",
            expert_review_status="VERIFIED",
            kannada_term_status="INSTITUTIONALLY_DOCUMENTED",
            raw_markdown="test",
            body_markdown="## 1. Proprietary Text\nVerbatim copyrighted text here.",
            file_path=tmp_path / "restricted.md",
        )
        with pytest.raises(PermissionError, match="restricted"):
            processor.process_document(restricted_doc)

    def test_10_chemical_safety_banned_pesticide_detection(
        self, processor: KnowledgeProcessor
    ):
        """Verify that recommending banned pesticides triggers a chemical safety violation."""
        doc = processor.parse_curated_document(
            processor.curated_dir / "tomato_healthy.md"
        )
        bad_chunk = KnowledgeChunk(
            chunk_id="TEST_BANNED_001",
            doc_id=doc.id,
            topic=doc.topic,
            target_class=doc.target_class,
            section_heading="Unsafe Recommendation",
            text="To eliminate pests, spray Monocrotophos 36 SL at 2 mL per liter immediately.",
            word_count=13,
            character_count=82,
            source_ids=[doc.sources[0].id],
            citations=[{"id": doc.sources[0].id}],
            licence_status="SYNTHETIC_SUMMARY_ONLY",
            chunking_permission="PERMITTED_AS_SYNTHETIC",
            expert_review_status="VERIFIED",
            kannada_term_status="INSTITUTIONALLY_DOCUMENTED",
            content_hash="abc123hash",
        )
        report = processor.validate_knowledge_base([doc], [bad_chunk])
        assert not report.is_valid
        assert any("Banned pesticide 'monocrotophos'" in err for err in report.errors)

    def test_11_antibiotic_safety_guardrail(self, processor: KnowledgeProcessor):
        """Verify that direct antibiotic advice without restriction warning triggers violation."""
        doc = processor.parse_curated_document(
            processor.curated_dir / "tomato_healthy.md"
        )
        unsafe_antibiotic_chunk = KnowledgeChunk(
            chunk_id="TEST_ANTIBIOTIC_001",
            doc_id=doc.id,
            topic=doc.topic,
            target_class=doc.target_class,
            section_heading="Unsafe Antibiotic Advice",
            text="Farmers should spray Streptocycline at 1 g per 10 L to cure bacterial spot.",
            word_count=13,
            character_count=77,
            source_ids=[doc.sources[0].id],
            citations=[{"id": doc.sources[0].id}],
            licence_status="SYNTHETIC_SUMMARY_ONLY",
            chunking_permission="PERMITTED_AS_SYNTHETIC",
            expert_review_status="VERIFIED",
            kannada_term_status="INSTITUTIONALLY_DOCUMENTED",
            content_hash="def456hash",
        )
        report = processor.validate_knowledge_base([doc], [unsafe_antibiotic_chunk])
        assert not report.is_valid
        assert any("Antibiotic safety violation" in err for err in report.errors)

    def test_12_difenoconazole_dosage_guardrail(self, processor: KnowledgeProcessor):
        """Verify that recommending unapproved 1.0 mL/L for Difenoconazole triggers violation."""
        doc = processor.parse_curated_document(
            processor.curated_dir / "tomato_healthy.md"
        )
        high_dose_chunk = KnowledgeChunk(
            chunk_id="TEST_DOSE_001",
            doc_id=doc.id,
            topic=doc.topic,
            target_class=doc.target_class,
            section_heading="High Dosage",
            text="Apply Difenoconazole 25% EC at 1.0 mL per liter for early blight.",
            word_count=11,
            character_count=67,
            source_ids=[doc.sources[0].id],
            citations=[{"id": doc.sources[0].id}],
            licence_status="SYNTHETIC_SUMMARY_ONLY",
            chunking_permission="PERMITTED_AS_SYNTHETIC",
            expert_review_status="VERIFIED",
            kannada_term_status="INSTITUTIONALLY_DOCUMENTED",
            content_hash="ghi789hash",
        )
        report = processor.validate_knowledge_base([doc], [high_dose_chunk])
        assert not report.is_valid
        assert any(
            "High Difenoconazole dose (1.0 mL/L)" in err for err in report.errors
        )

    def test_13_end_to_end_jsonl_output_and_manifest(
        self, processor: KnowledgeProcessor
    ):
        """Verify end-to-end processing generates valid JSONL and manifest files."""
        chunks, report = processor.process_and_save()

        assert report.is_valid
        assert len(chunks) == 49
        assert report.documents_scanned == 10

        # Verify JSONL file exists and is parseable
        jsonl_path = processor.processed_dir / "knowledge_chunks.jsonl"
        assert jsonl_path.exists()

        lines = jsonl_path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 49

        first_chunk = json.loads(lines[0])
        assert "chunk_id" in first_chunk
        assert "doc_id" in first_chunk
        assert "target_class" in first_chunk
        assert "text" in first_chunk
        assert "citations" in first_chunk
        assert "content_hash" in first_chunk

        # Verify manifest file
        manifest_path = processor.processed_dir / "processing_manifest.json"
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["total_documents"] == 10
        assert manifest["total_chunks"] == 49
        assert manifest["output_file"] == "knowledge_chunks.jsonl"
        assert len(manifest["target_classes_covered"]) >= 6

