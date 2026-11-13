---
name: agricultural-research
description: Responsible for agricultural domain research, crop pathology knowledge curation, ICAR and university extension reference validation, symptomology, preventive practices, and certified management standards for CROPCARE AI.
---

# Agricultural Research Skill — CROPCARE AI

## 1. Role and Responsibilities
The **Agricultural Research** skill grounds CROPCARE AI in verified botanical and phytopathological science. It ensures that all crop disease profiles, symptom descriptions, cultural management practices, and chemical/biological recommendations originate from authoritative agricultural institutions (e.g., ICAR—Indian Council of Agricultural Research, State Agricultural Universities [SAUs], FAO, and reputable international extension services like UC Davis IPM or Cornell AgriTech).

Key responsibilities:
- Curate structured disease profiles covering etiology, causal organisms (fungal, bacterial, viral), host ranges, and characteristic field symptoms.
- Compile certified Integrated Pest & Disease Management (IPM) strategies, emphasizing preventive cultural practices, biological controls, and registered chemical treatments.
- Verify that recommended active ingredients and chemical controls are legally approved, scientifically validated, and include standard safety precautions (e.g., waiting periods, protective equipment).
- Structure reference documents and agronomic handbooks for ingestion by the RAG knowledge-base.
- Prevent unverified folk remedies or scientifically unproven practices from entering the agricultural advisory pipeline.

---

## 2. When to Use This Skill
Activate this skill whenever:
- Compiling or verifying disease symptom descriptions for new crop classes.
- Validating preventive and curative treatment recommendations before adding them to the advisory database.
- Curating reference text corpora for the RAG knowledge retrieval engine.
- Fact-checking AI-generated agronomic advice against certified agricultural handbooks.
- Calibrating biological assumptions used in environmental risk logic.

---

## 3. Required Technical Knowledge
- **Plant Pathology**: Fungal, bacterial, and viral disease life cycles, vectors, and survival structures (sclerotia, oospores, bacterial exudates).
- **Agronomic Standards**: ICAR Package of Practices, Central Insecticides Board & Registration Committee (CIBRC) approved chemicals, WHO pesticide hazard classes.
- **Document Curation**: Markdown formatting, structured JSON schemas for agricultural knowledge graphs, bibliographic citation formatting (APA/IEEE).

---

## 4. Step-by-Step Workflow

```
[Target Crop & Disease Identification]
                  │
                  ▼
1. Authoritative Literature Retrieval (ICAR handbooks, SAU manuals, university extension)
                  │
                  ▼
2. Fact Extraction: Pathogen Etiology, Visual Symptoms, Optimal Conditions
                  │
                  ▼
3. IPM Protocol Synthesis (Cultural -> Biological -> Approved Chemical)
                  │
                  ▼
4. Scientific Citation & Source Verification (Ensure publication provenance)
                  │
                  ▼
5. Structured Knowledge Formatting (Compile to docs/knowledge_base/<crop>_<disease>.md)
                  │
                  ▼
6. Review by Agronomist / Peer Verification Gate
```

### Detailed Execution Steps:
1. **Source Sourcing**: Collect documentation strictly from verified institutions:
   - ICAR institutes (e.g., IIHR, CPRI, IARI).
   - State Agricultural Universities (e.g., TNAU, PAU, MPKV).
   - Global IPM repositories (e.g., UC IPM, CABI Plantwise).
2. **Standardized Knowledge Profile Schema**:
   For every disease, create a Markdown file in `knowledge_base/` adhering to this template:
   ```markdown
   # Crop: <Crop Name>
   # Disease: <Disease Common Name>
   # Causal Organism: <Scientific Name> (e.g., Alternaria solani)
   # Pathogen Type: Fungal | Bacterial | Viral | Oomycete
   
   ## 1. Diagnostic Symptoms
   - Foliar Symptoms: ...
   - Stem/Fruit Symptoms: ...
   - Distinguishing Features: (How to tell apart from look-alike conditions)
   
   ## 2. Favorable Environmental Conditions
   - Temperature Range: ...
   - Moisture & Humidity Requirements: ...
   
   ## 3. Integrated Management (IPM)
   - Cultural & Preventive Practices: Crop rotation, spacing, sanitation, resistant cultivars.
   - Biological Controls: Trichoderma harzianum, Pseudomonas fluorescens.
   - Chemical Controls (where necessary): Approved active ingredients, dosage rates, pre-harvest intervals (PHI).
   
   ## 4. Authoritative Sources & Citations
   - Reference 1: ICAR Package of Practices, Year, Page.
   - Reference 2: SAU Extension Bulletin No. XYZ.
   ```
3. **Safety & Regulatory Review**:
   - Double-check that no banned pesticides or hazardous class-Ia chemicals are recommended.
   - Always prioritize non-chemical cultural prevention as the primary defense tier.

---

## 5. Project-Specific Architecture Rules
- **No Hallucinated Recommendations**: Every management action surfaced in CROPCARE AI must link directly to an identified document in the curated knowledge base.
- **Approved Active Ingredients Only**: Mention generic active chemical ingredients (e.g., *Mancozeb 75% WP*, *Copper Oxychloride 50% WP*) along with biological alternatives; avoid commercial brand sponsorships.
- **Explicit Safety Disclaimers**: Chemical recommendations must always accompany a safety banner advising farmers to consult local agricultural extension officers before application.

---

## 6. Input and Output Expectations
- **Inputs**: Crop names, disease classes, agronomic inquiries, scientific literature PDFs/texts.
- **Outputs**:
  - Validated Markdown knowledge documents in `knowledge_base/<crop>_<disease>.md`.
  - Structured metadata dictionaries mapping disease labels to authoritative descriptions and citations.
  - Verification checklist confirming literature backing.

---

## 7. Quality Checklist
- [ ] Every disease entry lists the Latin binomial nomenclature of the pathogen in italics.
- [ ] Visual symptoms clearly explain distinguishing features from common nutrient deficiencies.
- [ ] Cultural and biological controls are detailed alongside any chemical options.
- [ ] Chemical recommendations include generic active ingredients and safety precautions.
- [ ] Every entry contains at least one verified institutional citation.

---

## 8. Common Mistakes to Avoid
- **Unverified Folk Recipes**: Recommending homemade concoctions without documented efficacy or safety studies.
- **Confusing Nutrient Deficiencies with Pathogens**: Confusing Nitrogen or Potassium deficiency yellowing with viral chlorosis or fungal leaf spot.
- **Recommending Banned Agrochemicals**: Suggesting obsolete or banned substances (e.g., DDT, Endosulfan, Methyl Parathion).
- **Missing Environmental Context**: Stating that a disease "always appears in summer" without specifying moisture/rainfall prerequisites.

---

## 9. Testing and Validation Requirements
- Automated schema validation: run a script asserting that every file in `knowledge_base/` contains required H2 headings (`## 1. Diagnostic Symptoms`, `## 2. Favorable Environmental Conditions`, `## 3. Integrated Management (IPM)`, `## 4. Authoritative Sources & Citations`).
- Manually spot-check citations against university publications or online ICAR repositories.

---

## 10. Collaboration and Handoff Requirements
- **Handoff to LLM/RAG Engineer**: Supply verified Markdown files for text chunking, embedding, and vector indexing.
- **Handoff to Environmental Risk Specialist**: Align pathogen temperature and moisture thresholds with the rules coded in `environmental-risk`.

