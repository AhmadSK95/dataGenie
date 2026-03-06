# dataGenie — Data Pipeline Design

## Pipeline Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                     DATA PIPELINE                                │
│                                                                  │
│  Stage 1        Stage 2          Stage 3         Stage 4         │
│  INGEST    →    NORMALIZE   →    PROFILE    →    UNDERSTAND      │
│                                                                  │
│  Parse raw      Convert to       Statistical     LLM semantic    │
│  formats        Arrow/Parquet    fingerprint     inference       │
│                                                                  │
│  CSV, Excel     Type coercion    Per-column      Column desc     │
│  PDF, DB        Null handling    stats           Semantic types  │
│                 Encoding fix     Quality score   Relationships   │
│                                  Distributions   Insights        │
│                                                                  │
│                          Stage 5                                 │
│                          STORE & INDEX                           │
│                                                                  │
│                          Parquet files                           │
│                          DuckDB registration                     │
│                          SQLite metadata                         │
│                          Semantic model JSON                     │
└──────────────────────────────────────────────────────────────────┘
```

---

## Stage 1: Ingest (Format-Specific Parsing)

### 1.1 CSV Ingestion

```python
class CSVIngester:
    """
    Pipeline: detect encoding → detect dialect → parse → Arrow table
    """

    def ingest(self, file_path: Path) -> IngestResult:
        # Step 1: Encoding detection
        encoding = chardet.detect(file_path.read_bytes())['encoding']
        # Fallback chain: detected → utf-8 → latin-1

        # Step 2: Dialect detection (delimiter, quoting, escaping)
        dialect = clevercsv.Sniffer().sniff(
            file_path.read_text(encoding=encoding, errors='replace')[:10000]
        )

        # Step 3: Header detection
        # Heuristic: first row with all non-numeric, unique values = header
        # Edge case: metadata rows before header (skip rows with <50% fill rate)

        # Step 4: Parse to Arrow
        table = pyarrow.csv.read_csv(
            file_path,
            read_options=ReadOptions(encoding=encoding, skip_rows=skip_count),
            parse_options=ParseOptions(delimiter=dialect.delimiter),
            convert_options=ConvertOptions(auto_dict_encode=True)
        )

        return IngestResult(tables=[table], metadata={...})
```

**Edge cases handled**:
- BOM markers (UTF-8-BOM)
- Mixed line endings (CRLF/LF)
- Quoted fields with embedded delimiters
- Metadata rows above the actual data (date, title, source lines)
- Empty rows/columns
- Inconsistent column counts (ragged CSVs)

### 1.2 Excel Ingestion

```python
class ExcelIngester:
    """
    Pipeline: per sheet → detect data region → handle merges → Arrow table
    """

    def ingest(self, file_path: Path) -> IngestResult:
        workbook = openpyxl.load_workbook(file_path, data_only=True)
        tables = []

        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]

            # Skip empty sheets
            if sheet.max_row < 2:
                continue

            # Step 1: Detect data region (skip title rows, notes)
            data_start_row = self.find_data_start(sheet)

            # Step 2: Handle merged cells (unmerge and fill)
            self.unmerge_and_fill(sheet)

            # Step 3: Detect hierarchical headers
            headers = self.detect_headers(sheet, data_start_row)

            # Step 4: Extract to Arrow table
            table = self.sheet_to_arrow(sheet, headers, data_start_row)
            tables.append(NamedTable(name=sheet_name, table=table))

        return IngestResult(tables=tables, metadata={...})
```

**Edge cases handled**:
- Merged cells (unmerge and forward-fill values)
- Hidden rows/columns (skip by default, flag for user)
- Formula cells (use computed values via `data_only=True`)
- Multi-level headers (flatten to "Level1 - Level2" naming)
- Named ranges
- Multiple data tables per sheet (detect via empty row/column gaps)

### 1.3 PDF Ingestion

```python
class PDFIngester:
    """
    Pipeline: classify pages → extract tables → extract text → OCR if needed → Arrow tables
    """

    def ingest(self, file_path: Path) -> IngestResult:
        # Step 1: Classify PDF type
        pdf_type = self.classify(file_path)  # native_text, scanned, mixed

        # Step 2: Layout analysis via Unstructured.io
        elements = partition_pdf(
            filename=str(file_path),
            strategy="hi_res",  # Uses layout detection model
            infer_table_structure=True,
            extract_images_in_pdf=True,
        )

        tables = []
        text_blocks = []
        images = []

        for element in elements:
            if isinstance(element, Table):
                # Convert HTML table to Arrow
                arrow_table = self.html_table_to_arrow(element.metadata.text_as_html)
                tables.append(NamedTable(
                    name=f"page_{element.metadata.page_number}_table",
                    table=arrow_table
                ))
            elif isinstance(element, NarrativeText | Title):
                text_blocks.append(element.text)
            elif isinstance(element, Image):
                images.append(element)

        # Step 3: OCR for scanned pages (if no text extracted)
        if pdf_type in ("scanned", "mixed"):
            ocr_results = self.ocr_pages(file_path)
            # Merge OCR results with existing extractions

        return IngestResult(
            tables=tables,
            text="\n".join(text_blocks),
            images=images,
            metadata={...}
        )
```

**Edge cases handled**:
- Scanned PDFs (OCR via pytesseract/PaddleOCR)
- Tables spanning multiple pages
- Tables without visible borders (stream detection)
- Mixed content (text + tables + images on same page)
- Rotated pages
- Password-protected PDFs (prompt for password)
- Multi-column layouts

### 1.4 Database Ingestion

```python
class DatabaseIngester:
    """
    Pipeline: connect → introspect schema → sample/import → Arrow tables
    """

    def ingest(self, connection_config: DBConfig) -> IngestResult:
        # Step 1: Connect and introspect
        connection_url = self.build_url(connection_config)
        schema = self.introspect_schema(connection_url)
        # Returns: tables, columns, types, row counts, foreign keys

        # Step 2: User selects tables (or all)
        # Frontend shows schema tree, user picks tables to import

        # Step 3: Import via ConnectorX (fastest path to Arrow)
        tables = []
        for table_name in selected_tables:
            # For large tables: sample first, full import on demand
            row_count = schema.tables[table_name].row_count

            if row_count > 1_000_000:
                # Smart sampling: stratified if possible, random otherwise
                query = f"SELECT * FROM {table_name} ORDER BY RANDOM() LIMIT 100000"
            else:
                query = f"SELECT * FROM {table_name}"

            arrow_table = connectorx.read_sql(
                connection_url, query, return_type="arrow"
            )
            tables.append(NamedTable(name=table_name, table=arrow_table))

        return IngestResult(tables=tables, metadata={"schema": schema, ...})
```

**Supported databases**: PostgreSQL, MySQL, SQLite, SQL Server, Oracle (via ConnectorX)

---

## Stage 2: Normalize

All format-specific outputs converge here into a standard internal representation.

```python
class Normalizer:
    """Convert raw Arrow tables to clean, typed, consistent tables."""

    def normalize(self, ingest_result: IngestResult) -> list[NormalizedTable]:
        normalized = []

        for named_table in ingest_result.tables:
            table = named_table.table

            # Step 1: Clean column names
            table = self.clean_column_names(table)
            # lowercase, strip whitespace, replace spaces with underscores
            # handle duplicates: "revenue", "revenue_2"

            # Step 2: Type inference and coercion
            for col_name in table.column_names:
                column = table.column(col_name)
                inferred_type = self.infer_best_type(column)
                # Tries: int → float → date → datetime → boolean → string
                table = table.set_column(
                    table.schema.get_field_index(col_name),
                    col_name,
                    column.cast(inferred_type)
                )

            # Step 3: Null handling
            # Don't drop nulls — flag them for profiling
            null_report = self.analyze_nulls(table)

            # Step 4: Date parsing (multi-format)
            # Try common formats: ISO 8601, US (MM/DD/YYYY), EU (DD/MM/YYYY)
            # Disambiguate via value ranges (month > 12 → must be day)
            table = self.parse_dates(table)

            # Step 5: Save as Parquet
            parquet_path = self.save_parquet(table, dataset_id, named_table.name)

            # Step 6: Register in DuckDB
            self.register_in_duckdb(parquet_path, named_table.name)

            normalized.append(NormalizedTable(
                name=named_table.name,
                parquet_path=parquet_path,
                schema=table.schema,
                row_count=len(table),
                null_report=null_report,
            ))

        return normalized
```

### Column Name Cleaning Rules
1. Strip leading/trailing whitespace
2. Convert to lowercase
3. Replace spaces and special chars with underscores
4. Remove consecutive underscores
5. Prefix with `col_` if starts with number
6. Append `_N` for duplicate names
7. Preserve original name in metadata for display

### Type Inference Priority
```
For each column (string type from source):
  1. Try integer (all values parseable as int?)
  2. Try float (all values parseable as float?)
  3. Try date (match common date patterns?)
  4. Try datetime (match datetime patterns?)
  5. Try boolean (only true/false/yes/no/1/0?)
  6. Keep as string

  Threshold: 95% parseable = coerce (remaining 5% become null with warning)
```

---

## Stage 3: Profile

Statistical fingerprinting of every column and the dataset as a whole. Runs as Celery background task.

```python
class Profiler:
    """Generate comprehensive statistical profile for a dataset."""

    def profile(self, dataset_id: str) -> DatasetProfile:
        tables = self.load_tables(dataset_id)
        column_profiles = []

        for table in tables:
            df = polars.from_arrow(table.to_arrow())

            for col_name in df.columns:
                col = df[col_name]
                profile = self.profile_column(col, col_name)
                column_profiles.append(profile)

        # Dataset-level stats
        dataset_profile = DatasetProfile(
            row_count=sum(t.row_count for t in tables),
            column_count=sum(len(t.schema) for t in tables),
            table_count=len(tables),
            completeness=self.compute_completeness(column_profiles),
            quality_score=self.compute_quality_score(column_profiles),
            columns=column_profiles,
            correlations=self.compute_correlations(tables),
            duplicate_rows=self.detect_duplicates(tables),
        )

        return dataset_profile

    def profile_column(self, col: polars.Series, name: str) -> ColumnProfile:
        dtype = col.dtype

        base = ColumnProfile(
            name=name,
            arrow_type=str(dtype),
            total_count=len(col),
            null_count=col.null_count(),
            null_percentage=col.null_count() / len(col) * 100,
            unique_count=col.n_unique(),
            unique_percentage=col.n_unique() / len(col) * 100,
        )

        if dtype in (polars.Int64, polars.Float64):
            base.numeric_stats = NumericStats(
                mean=col.mean(),
                median=col.median(),
                std=col.std(),
                min=col.min(),
                max=col.max(),
                q25=col.quantile(0.25),
                q75=col.quantile(0.75),
                skewness=col.skew(),
                kurtosis=col.kurtosis(),
                zeros_count=col.filter(col == 0).len(),
                histogram=self.compute_histogram(col),
            )

        elif dtype == polars.Utf8:
            base.string_stats = StringStats(
                min_length=col.str.len_chars().min(),
                max_length=col.str.len_chars().max(),
                avg_length=col.str.len_chars().mean(),
                most_common=col.value_counts().head(10).to_dicts(),
                pattern_analysis=self.detect_patterns(col),
            )

        elif dtype in (polars.Date, polars.Datetime):
            base.temporal_stats = TemporalStats(
                min_date=col.min(),
                max_date=col.max(),
                date_range_days=(col.max() - col.min()).days,
                most_common_day_of_week=self.most_common_dow(col),
                gaps=self.detect_temporal_gaps(col),
            )

        # Classify column role
        base.inferred_role = self.classify_role(base)
        # Returns: "identifier", "categorical", "numeric_continuous",
        #          "numeric_discrete", "temporal", "text", "boolean", "constant"

        return base
```

### Quality Score Computation

```python
def compute_quality_score(self, columns: list[ColumnProfile]) -> QualityScore:
    issues = []

    for col in columns:
        # Check completeness
        if col.null_percentage > 50:
            issues.append(QualityIssue("high_nulls", col.name, "critical"))
        elif col.null_percentage > 10:
            issues.append(QualityIssue("moderate_nulls", col.name, "warning"))

        # Check uniqueness (potential duplicates)
        if col.unique_percentage < 1 and col.inferred_role == "identifier":
            issues.append(QualityIssue("low_uniqueness_id", col.name, "critical"))

        # Check for constant columns
        if col.unique_count == 1:
            issues.append(QualityIssue("constant_column", col.name, "info"))

        # Check for suspicious patterns
        if col.numeric_stats and col.numeric_stats.std == 0:
            issues.append(QualityIssue("zero_variance", col.name, "warning"))

    # Overall score: 100 - penalty
    critical_penalty = sum(15 for i in issues if i.severity == "critical")
    warning_penalty = sum(5 for i in issues if i.severity == "warning")
    score = max(0, 100 - critical_penalty - warning_penalty)

    return QualityScore(score=score, issues=issues)
```

### Correlation Detection

```python
def compute_correlations(self, tables: list[NormalizedTable]) -> list[Correlation]:
    """Compute pairwise correlations for numeric columns."""
    correlations = []

    for table in tables:
        df = polars.from_arrow(table.to_arrow())
        numeric_cols = [c for c in df.columns if df[c].dtype in (polars.Int64, polars.Float64)]

        for i, col_a in enumerate(numeric_cols):
            for col_b in numeric_cols[i+1:]:
                # Drop rows where either is null
                valid = df.select([col_a, col_b]).drop_nulls()
                if len(valid) < 10:
                    continue

                pearson = valid[col_a].pearson_corr(valid[col_b])

                if abs(pearson) > 0.5:  # Only report meaningful correlations
                    correlations.append(Correlation(
                        column_a=col_a,
                        column_b=col_b,
                        pearson=pearson,
                        strength="strong" if abs(pearson) > 0.7 else "moderate",
                    ))

    return correlations
```

---

## Stage 4: Understand (LLM Semantic Inference)

Uses the LLM to generate human-meaningful understanding of the data. Runs after profiling completes.

### 4.1 Column Understanding

```python
class SemanticUnderstanding:

    def understand_columns(self, dataset_id: str) -> SemanticModel:
        profile = self.load_profile(dataset_id)
        tables = self.load_tables(dataset_id)

        # Build context for LLM
        context = self.build_schema_context(profile, tables)
        # Includes: column names, types, sample values (5 per column),
        #           basic stats, null counts, unique counts

        # Single LLM call for all columns
        descriptions = instructor_client.chat.completions.create(
            model=active_model,
            response_model=list[ColumnDescription],
            messages=[
                {"role": "system", "content": COLUMN_UNDERSTANDING_PROMPT},
                {"role": "user", "content": context},
            ],
        )

        # Build relationship map
        relationships = self.detect_relationships(profile, descriptions)

        return SemanticModel(
            dataset_id=dataset_id,
            columns=descriptions,
            relationships=relationships,
            domain=self.classify_domain(descriptions),
        )
```

### 4.2 Relationship Detection

```python
def detect_relationships(self, profile, descriptions) -> list[Relationship]:
    relationships = []

    # Statistical: correlated columns (from profiling)
    for corr in profile.correlations:
        relationships.append(Relationship(
            type="correlation",
            column_a=corr.column_a,
            column_b=corr.column_b,
            strength=corr.strength,
        ))

    # Structural: potential foreign keys
    # If column A has all unique values and column B's values are a subset of A
    for col_a in profile.columns:
        if col_a.unique_percentage > 99:  # Candidate primary key
            for col_b in profile.columns:
                if col_b.name == col_a.name:
                    continue
                if self.is_subset(col_b.values_sample, col_a.values_sample):
                    relationships.append(Relationship(
                        type="potential_foreign_key",
                        column_a=col_a.name,  # Referenced (PK)
                        column_b=col_b.name,  # Referencing (FK)
                        confidence=0.6,  # Low — needs user confirmation
                    ))

    # Semantic: LLM-detected relationships
    # "order_date and ship_date are related temporal events"
    # Handled in the LLM call above

    return relationships
```

### 4.3 Insight Generation

```python
def generate_insights(self, dataset_id: str) -> list[Insight]:
    profile = self.load_profile(dataset_id)
    semantic_model = self.load_semantic_model(dataset_id)

    # Build rich context
    context = self.build_insight_context(profile, semantic_model)

    # LLM generates insights
    insights = instructor_client.chat.completions.create(
        model=active_model,
        response_model=list[Insight],
        messages=[
            {"role": "system", "content": INSIGHT_GENERATION_PROMPT},
            {"role": "user", "content": context},
        ],
        max_retries=2,
    )

    # Sort by importance
    insights.sort(key=lambda i: i.importance, reverse=True)

    # Return top 10
    return insights[:10]
```

---

## Stage 5: Store & Index

### Storage Layout

```
/data/datasets/{dataset_id}/
  ├── raw/
  │   └── original_file.csv          # Original uploaded file (preserved)
  │
  ├── tables/
  │   ├── main.parquet                # For single-table files (CSV, single-sheet)
  │   ├── sheet_sales.parquet         # For multi-sheet Excel
  │   ├── sheet_inventory.parquet
  │   ├── page_1_table.parquet        # For PDF-extracted tables
  │   └── page_3_table.parquet
  │
  ├── profile.json                    # Full statistical profile
  ├── semantic_model.json             # Column descriptions, relationships, domain
  ├── insights.json                   # Auto-generated insights
  └── metadata.json                   # Source info, timestamps, processing log
```

### DuckDB Registration

```python
def register_dataset(self, dataset_id: str, tables: list[NormalizedTable]):
    """Register all Parquet files so DuckDB can query them."""
    con = duckdb.connect(self.duckdb_path)

    for table in tables:
        view_name = f"ds_{dataset_id}_{table.name}"
        con.execute(f"""
            CREATE OR REPLACE VIEW {view_name} AS
            SELECT * FROM read_parquet('{table.parquet_path}')
        """)

    con.close()
```

All analytical queries run against these DuckDB views. The Conversation Engine generates SQL referencing these view names.

---

## Pipeline Orchestration (Celery)

### Task Chain

```python
from celery import chain

def process_dataset(dataset_id: str, file_path: str, source_type: str):
    """Trigger the full pipeline as a Celery task chain."""
    pipeline = chain(
        parse_and_normalize.s(dataset_id, file_path, source_type),
        profile_dataset.s(dataset_id),
        understand_columns.s(dataset_id),
        generate_insights.s(dataset_id),
        mark_dataset_ready.s(dataset_id),
    )
    pipeline.apply_async()

@celery_app.task(bind=True, max_retries=1)
def parse_and_normalize(self, dataset_id, file_path, source_type):
    # ... ingestion + normalization logic
    # Updates dataset status to "profiling"

@celery_app.task(bind=True, max_retries=1)
def profile_dataset(self, dataset_id):
    # ... profiling logic
    # Updates dataset status to "understanding"

@celery_app.task(bind=True, max_retries=1)
def understand_columns(self, dataset_id):
    # ... LLM semantic understanding
    # Updates dataset status to "generating_insights"

@celery_app.task(bind=True, max_retries=1)
def generate_insights(self, dataset_id):
    # ... LLM insight generation
    # Updates dataset status to "ready"

@celery_app.task
def mark_dataset_ready(self, dataset_id):
    # Final status update + WebSocket notification to frontend
```

### Progress Tracking

Frontend receives real-time progress via WebSocket:

```json
{"dataset_id": "abc123", "status": "parsing", "progress": 0.2}
{"dataset_id": "abc123", "status": "profiling", "progress": 0.5}
{"dataset_id": "abc123", "status": "understanding", "progress": 0.7}
{"dataset_id": "abc123", "status": "generating_insights", "progress": 0.9}
{"dataset_id": "abc123", "status": "ready", "progress": 1.0}
```

---

## Performance Targets

| Operation | Target | Approach |
|-----------|--------|----------|
| CSV upload (10MB) | < 5s parse + normalize | PyArrow streaming reader |
| CSV upload (100MB) | < 30s parse + normalize | PyArrow with chunked reading |
| Excel upload (5MB, 3 sheets) | < 10s | openpyxl + parallel sheet processing |
| PDF upload (20 pages) | < 60s | Unstructured.io hi_res strategy |
| PDF upload (50 pages) | < 120s | Allow longer, show progress |
| Data profiling (100K rows) | < 10s | Polars (parallel, Rust-based) |
| Data profiling (1M rows) | < 30s | Polars with sampling for distributions |
| Column understanding (20 cols) | < 15s | Single LLM call |
| Insight generation | < 15s | Single LLM call |
| **Total: upload to insights ready** | **< 60s** (typical CSV) | Pipeline is async, user sees progress |

---

## Data Size Limits

| Format | Max File Size | Max Rows | Strategy for Exceeding |
|--------|--------------|----------|----------------------|
| CSV | 100MB | ~5M rows | Warn user, sample to 1M for profiling |
| Excel | 50MB | ~1M rows | Warn user, sample large sheets |
| PDF | 50MB / 200 pages | — | Process in chunks, show progress |
| Database | — | 1M rows imported | Smart sampling for larger tables |
