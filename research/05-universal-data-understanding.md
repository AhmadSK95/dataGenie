# Universal Data Understanding — Approaches & Tools

## 1. Universal Data Understanding Techniques

### 1A. Ontology-Based Approaches
- **Schema.org vocabulary mapping**: ~800 types, ~1,400 properties. Map column names/values against Schema.org for instant semantic grounding.
- **Knowledge graph construction**: KARMA framework uses multi-agent LLM architecture for schema-guided extraction with entity normalization.
- **Multi-layer architecture**: Data layer (raw) -> Schema layer (ontology) -> Knowledge layer (entities/relationships) -> Application layer (queries).

**Libraries**: rdflib, Owlready2, Neo4j/FalkorDB, LlamaIndex KnowledgeGraphIndex

### 1B. LLM-Based Semantic Understanding
- **Multi-level prompt architecture** (LLMDap, VLDB 2025):
  - Table-level: "What is this dataset about?"
  - Schema-level: "Which columns belong together?"
  - Column-level: "What does each column mean?"
- **RAG-enhanced profiling**: Vector search + LLM reasoning for context-aware inference
- **Schema linking** (X-SQL): Deep table understanding improved text-to-SQL accuracy by 7%

**Implementation pattern**:
1. Extract table name, column names, first N rows, data types
2. Compute basic stats (nulls, uniques, min/max, distributions)
3. Construct structured prompt with all the above
4. Ask LLM to produce: dataset description, per-column semantic type + description, relationships, primary/foreign keys, domain classification
5. Cache results and refine with user feedback

### 1C. Statistical Fingerprinting
- **Sherlock** (MIT): 1,588 features per column (statistical, character distribution, word embeddings, paragraph vectors). 78 semantic types from DBpedia.
- **SATO** (UMass): Builds on Sherlock + topic modeling + CRF for inter-column dependencies. +14.4% macro F1 over Sherlock.
- **Pythagoras** (EDBT 2024): Semantic type detection specifically for numerical data (hardest case).

**Feature categories**:
| Category | Features | Purpose |
|----------|----------|---------|
| Global stats | mean, median, std, skew, kurtosis | Distinguish age vs revenue |
| Value distributions | histogram bins, percentiles | Normal vs power-law |
| String patterns | regex matches, length distribution | Emails, phones, dates |
| Cardinality | unique ratio, top-K frequency | Categorical vs continuous |
| Null patterns | null %, position of nulls | Optional fields |
| Temporal patterns | periodicity, trends | Time series |

### 1D. Cross-Referencing Known Schemas
- Vector index of known columns (from public datasets, Schema.org)
- Embed column name + sample values, find nearest neighbors
- Table-to-knowledge-graph matching using LLMs with metadata

### 1E. Few-Shot Learning from User Corrections
- Active learning loop: present best guess -> user corrects -> store correction with fingerprint -> use as few-shot example next time
- Per-organization memory for naming conventions
- Confidence calibration: only ask when below threshold

---

## 2. Multi-Format Data Normalization

### Canonical Format: Apache Arrow
**All input formats convert to Arrow tables as first step. All downstream processing is format-agnostic.**

Why Arrow:
- Zero-copy reads across languages
- Rich type system (including nested types, timestamps, dictionaries)
- Native null handling
- Direct Parquet read/write for persistence
- No serialization overhead

### Format-Specific Ingestion

**CSV**: `pyarrow.csv.read_csv()` primary, `clevercsv` for robust dialect detection, `chardet` for encoding

**Excel**: `openpyxl` for .xlsx, `fastexcel` (Rust-based calamine) for speed. Each sheet = separate Arrow table. Resolve formulas to values.

**PDF**:
- Tabular: Camelot (lattice + stream), Tabula (Java-based)
- Complex/mixed: Unstructured.io (open-source ETL, 30+ connectors, layout parsing)
- Scanned/OCR: pytesseract or PaddleOCR + img2table
- Deep learning: PdfTable unified toolkit

**Database**: SQLAlchemy + ConnectorX (fastest DB-to-Arrow, supports PostgreSQL, MySQL, SQLite, SQL Server, Oracle)

### Metadata Preservation
Every conversion preserves: original format, encoding, sheet names, page numbers, table positions (PDF), DB schema, foreign keys, column comments, formulas (Excel), timestamps.

### Persistence: Parquet + DuckDB
- **Parquet**: Columnar storage, excellent compression, schema evolution, predicate pushdown
- **DuckDB**: Embeddable analytical SQL engine, native Arrow/Parquet, in-process (no server)

---

## 3. Context Inference Without Domain Configuration

### Domain Classification
Multi-signal approach:
1. **Column name signals**: "diagnosis_code" -> Healthcare, "ticker" -> Finance, "SKU" -> Retail
2. **Value-based signals**: ICD-10 codes -> Healthcare, ISIN patterns -> Finance, lat/long -> Geospatial
3. **LLM classification**: Present columns + samples, classify into verticals with confidence
4. **Ensemble**: Weighted voting across all signals

### Relevant Question Generation
1. **Column-type templates**: temporal + numeric -> "trend over time?", categorical + numeric -> "how does X vary by Y?"
2. **LLM generation**: Feed profile, ask "what are the 10 most important business questions?"
3. **Domain-specific banks**: Question templates per domain after classification

### Analytical Method Selection
| Data Pattern | Suggested Method |
|---|---|
| Time series + numeric | Trend, forecasting, seasonality |
| Categorical + numeric | Group-by, ANOVA, chi-square |
| Two numeric columns | Scatter, regression, correlation |
| High cardinality text | NLP, topic modeling, clustering |
| Geographic data | Spatial analysis, choropleth |
| Transaction-like | Cohort, RFM segmentation |

### Visualization Type Selection
| Data Combination | Chart |
|---|---|
| 1 categorical + 1 numeric | Bar chart |
| 1 temporal + 1 numeric | Line chart |
| 2 numeric | Scatter plot |
| Categorical + proportion | Pie/donut |
| Geographic + numeric | Choropleth map |
| Multiple numeric | Heatmap |
| Hierarchical + numeric | Treemap |

**Tools**: Lux (auto viz recommendation), Altair/Vega-Lite (declarative), Plotly (interactive)

---

## 4. Dynamic Semantic Layer

### The Problem
dbt Semantic Layer achieves 83% NL query accuracy vs ~40% for raw SQL. A semantic layer is not optional — it's the difference between a demo and a product. But we need to generate it dynamically for any dataset.

### Recommended Hybrid Architecture
```
User uploads data
  -> Format normalization (Arrow)
  -> Statistical profiling (ydata-profiling)
  -> LLM semantic inference (column meanings, relationships, metrics)
  -> Auto-generate semantic model
  -> User validates/corrects
  -> Semantic model persisted
  -> LLM queries through semantic layer for accuracy
```

### Key Insight
LLM-generated semantic catalogs improved SQL generation accuracy by up to 27%.

---

## 5. Production-Ready Tools Summary

### Data Ingestion
| Tool | Purpose | Ready? |
|---|---|---|
| Apache Arrow (PyArrow) | Universal in-memory format | Yes |
| Polars | Fast DataFrame (Arrow-native) | Yes |
| DuckDB | Embedded analytical SQL | Yes |
| Unstructured.io | Multi-format doc parsing | Yes |
| ConnectorX | Fast DB-to-Arrow | Yes |
| Camelot | PDF table extraction | Yes |
| FastExcel | Fast Excel reading (Rust) | Yes |
| CleverCSV | Robust CSV dialect detection | Yes |

### Data Profiling
| Tool | Purpose | Ready? |
|---|---|---|
| ydata-profiling | Automated EDA/profiling | Yes (v4.18+) |
| Great Expectations | Data validation/quality | Yes |
| whylogs | Data logging/monitoring | Yes |
| Sweetviz | Visual EDA with comparison | Yes |

### Semantic Understanding
| Tool | Purpose | Ready? |
|---|---|---|
| Sherlock | DL semantic type detection | Research |
| SATO | Contextual type detection | Research |
| Cube.dev | Semantic layer + LLM API | Yes |
| OpenMetadata | Metadata catalog with ML | Yes |

### LLM Integration
| Tool | Purpose | Ready? |
|---|---|---|
| LangChain | LLM orchestration | Yes |
| LlamaIndex | Data framework for LLMs | Yes |
| Instructor | Structured LLM output | Yes |
| Outlines | Guaranteed valid JSON | Yes |

---

## Key Research Papers
1. "A Survey of LLM x DATA" (Tsinghua 2025)
2. "LLMDap: LLM-based Data Profiling" (VLDB 2025)
3. "X-SQL: Expert Schema Linking" (arXiv 2025)
4. "Sherlock: Semantic Data Type Detection" (KDD 2019)
5. "SATO: Contextual Semantic Type Detection" (VLDB 2020)
6. "Data Visualization Recommendation Review" (Info Vis 2026)
7. "Can LLMs Clean Up Your Mess?" (arXiv 2025)
8. "LinkAlign: Scalable Schema Linking" (EMNLP 2025)
