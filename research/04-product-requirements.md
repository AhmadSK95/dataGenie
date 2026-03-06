# dataGenie — Product Requirements (Draft)

## Product Vision
An AI-powered data analytics tool that democratizes data understanding for non-technical and semi-technical business users. Accepts any data format (CSV, Excel, PDF, database), understands the data deeply, answers questions conversationally, surfaces insights proactively, and explains every answer transparently with confidence scores and reasoning traces.

## Target Users
- Non-technical business users (marketing managers, ops leads, founders)
- Semi-technical users (product managers, growth analysts, business analysts)
- Both equally — same interface, same capabilities

## Deployment
- Self-hosted PoC — all functional capabilities exist standalone
- No cloud dependency for core functionality

## Data Model
- Static datasets only (no streaming/real-time for v1)
- Single-user MVP (no collaboration for v1)

---

## Feature Categories

### F1: Data Ingestion & Understanding

#### F1.1 File Upload
- CSV upload with auto-detection of delimiters, encoding, date formats, header rows
- Excel upload with multi-sheet support, merged cell handling, hierarchical header detection
- PDF upload with table extraction (both native and scanned/OCR)
- Auto-detection of file structure (where does the data start, what are headers vs metadata)

#### F1.2 Database Connectivity
- Connect to databases (PostgreSQL, MySQL, SQLite at minimum)
- Import/dump data locally for analysis (no live querying for v1)
- Schema introspection: list tables, columns, types, row counts
- Novel approaches: explore incremental sync, smart sampling for large tables

#### F1.3 Data Profiling (Automatic on Ingest)
- For every column: data type, unique count, null count, min/max, mean/median, distribution
- Overall dataset stats: row count, column count, memory footprint, completeness score
- Data quality flags: duplicates, inconsistent formats, outliers, suspicious patterns
- Automatic column classification: categorical, numerical, temporal, identifier, text, currency, boolean
- Relationship detection: potential foreign keys, correlated columns, redundant columns

#### F1.4 Schema Understanding
- AI-generated human-readable description of each column
- Inferred business meaning (e.g., "this appears to be customer acquisition date")
- Semantic type detection beyond data type (e.g., "this numeric column appears to be a US zip code")
- Confidence level for each inference
- User can confirm/correct AI's understanding (feedback loop)

### F2: Conversational Analytics

#### F2.1 Natural Language Querying
- User asks questions in plain English about their data
- System translates to analytical operations (aggregation, filtering, grouping, joins)
- Handles ambiguity: asks clarifying questions when intent is unclear
- Supports follow-up questions with conversation context
- Multi-turn conversations that build on previous answers

#### F2.2 Query Types Supported
- Descriptive: "What is the average revenue by region?"
- Comparative: "How does Q3 compare to Q2?"
- Trend: "Show me the revenue trend over the last 12 months"
- Distribution: "What does the age distribution look like?"
- Correlation: "Is there a relationship between marketing spend and sales?"
- Anomaly: "Are there any unusual patterns in the data?"
- Filtering: "Show me only customers from California with revenue > $10K"
- Top-N: "What are the top 5 products by revenue?"
- Segmentation: "Break down churn by customer segment"

#### F2.3 Data Explanation
- "Explain this dataset to me" — full overview with key characteristics
- "What is column X?" — AI explains what it likely represents with confidence
- "Summarize this data" — key statistics, notable patterns, data quality notes
- "What can I ask about this data?" — suggested questions based on column types and relationships

### F3: Analytics Engine

#### F3.1 Statistical Analysis
- Descriptive statistics (mean, median, mode, std dev, percentiles, quartiles)
- Correlation analysis (Pearson, Spearman, point-biserial)
- Distribution fitting and normality testing
- Hypothesis testing (t-test, chi-square, ANOVA) when appropriate
- Regression analysis (linear, logistic) for relationship quantification

#### F3.2 Pattern Detection
- Trend analysis (monotonic, seasonal, cyclical)
- Anomaly/outlier detection (IQR, Z-score, Isolation Forest)
- Clustering of similar records (K-means, DBSCAN)
- Segmentation analysis
- Change point detection

#### F3.3 Visualization Generation
- Auto-select appropriate chart type based on data and question
- Bar charts, line charts, scatter plots, histograms, box plots, heatmaps, pie charts
- Interactive visualizations (hover, zoom, filter)
- Multiple charts when needed to fully answer a question
- Clean, minimal aesthetic

#### F3.4 Predictive (Future Phase)
- Time series forecasting
- Classification predictions
- What-if scenario analysis

### F4: Explainability & Transparency

#### F4.1 Confidence Score
- Every answer includes a confidence score (0-100%)
- Score based on: data quality, statistical significance, method appropriateness, sample size
- Visual indicator (high/medium/low confidence)

#### F4.2 Reasoning Trace ("Explain Yourself")
- Behind an expandable section/button on every answer
- Shows step-by-step what the system did:
  1. How it interpreted the question
  2. What columns/data it selected and why
  3. What analytical method it chose and why
  4. What the raw computation was
  5. How it arrived at the conclusion
  6. What assumptions it made
  7. What limitations exist in this answer
- In plain language, not code (unless user requests code view)
- Optional: show the actual code/SQL generated (toggle for semi-technical users)

#### F4.3 Methodology Transparency
- Name the statistical method used
- Explain why this method was chosen over alternatives
- Note sample size and whether it's sufficient
- Flag when data quality might affect the answer
- Warn when correlation ≠ causation, Simpson's paradox risks, etc.

#### F4.4 Data Lineage
- Show which rows/columns contributed to the answer
- Highlight filtered vs. included data
- Show if any nulls/missing values were excluded and how

### F5: User Interface

#### F5.1 Data Input Area
- Drag-and-drop file upload
- Database connection form (host, port, database, credentials)
- Recent datasets / session history

#### F5.2 Data Overview Panel
- Dataset summary (rows, columns, completeness, quality score)
- Column explorer with AI descriptions
- Sample data preview
- Data quality alerts

#### F5.3 Conversation Window
- Chat interface for asking questions
- Rich responses with inline charts, tables, and explanations
- Suggested follow-up questions after each answer
- Conversation history / session management

#### F5.4 Explanation Panel
- Expandable "Explain Yourself" / reasoning trace for every answer
- Confidence indicator on every response
- Toggle between plain-language and code/technical view

#### F5.5 Minimal, Clean Design
- Focus on the conversation, not UI chrome
- Responsive (works on desktop, functional on tablet)
- Accessible (keyboard navigation, screen reader friendly)
- Dark/light mode

### F6: Data Handling & Privacy

#### F6.1 Local-First
- All data processed locally (self-hosted)
- No data sent to external APIs without explicit user consent
- Option to use local LLMs vs. cloud LLMs (user configurable)

#### F6.2 Data Management
- Persistent storage of imported datasets
- Dataset versioning (re-upload updated files)
- Dataset deletion (clean removal)
- Session history with ability to resume conversations

---

### F7: Proactive Analysis (On Data Load)

#### F7.1 Auto Data Profile
- Triggered automatically when data is uploaded or imported
- Dataset overview: rows, columns, size, completeness percentage
- Per-column profile: type, nulls, uniques, distribution shape, sample values
- Data quality score with specific issues flagged

#### F7.2 Auto Column Understanding
- AI-generated description of every column with confidence score
- Semantic type classification (beyond data type)
- Relationship map: detected correlations, potential joins, redundant columns

#### F7.3 Auto Insight Generation
- Top 5-10 notable patterns, trends, or anomalies surfaced automatically
- Key statistics highlighted
- Suggested questions the user might want to ask
- All with confidence scores and expandable reasoning traces

### F8: Export & Reporting

#### F8.1 Chart Export
- Export individual charts as PNG or SVG
- Export data tables as CSV or Excel
- Copy to clipboard

#### F8.2 Report Generation
- Export full conversation (questions + answers + charts) as PDF report
- Clean formatting with dataGenie branding
- Include confidence scores and reasoning traces in report (optional toggle)

#### F8.3 Data Export
- Export processed/cleaned data as CSV or Excel
- Export analysis results as structured data

### F9: LLM Configuration

#### F9.1 Cloud LLM Support
- Claude API integration
- OpenAI API integration
- API key configuration in settings

#### F9.2 Local LLM Support
- Ollama integration for running local models
- Support for common open-source models (Llama, Mistral, etc.)
- User selects model in settings

#### F9.3 LLM Switching
- User can switch between cloud and local LLM at any time
- System gracefully handles capability differences between models
- Clear indication of which LLM is active

---

## Non-Functional Requirements

### Performance
- File upload: handle up to 100MB CSV/Excel, 50MB PDF
- Query response time: < 10 seconds for simple questions, < 30 seconds for complex analysis
- Visualization render: < 3 seconds

### Reliability
- Graceful error handling (never crash on bad data, explain the problem)
- Handle malformed files with best-effort parsing + user notification
- Timeout handling for long-running analyses

### Security
- Database credentials encrypted at rest
- No data persistence beyond user's session (configurable)
- Audit log of all operations

---

## Decisions Made

| Question | Decision |
|----------|----------|
| Target users | Both non-technical and semi-technical equally |
| Deployment | Self-hosted PoC, all capabilities standalone |
| Data sources | File upload (CSV, Excel, PDF) + DB connectivity |
| DB approach | Import/dump data locally for analysis |
| Collaboration | Single-user MVP |
| Data freshness | Static datasets only |
| LLM strategy | Both cloud API (Claude/GPT) AND local LLM (Ollama) from day one |
| Proactive analysis | Auto-generate profile, column descriptions, and top insights on load |
| PDF depth | Full document intelligence: tables, text, images, charts, OCR |
| Export | Full: charts as PNG/SVG, data as CSV/Excel, conversation as PDF report |

## Remaining Open Questions
1. Visualization library preference: any constraints?
2. Priority ranking of file types for build order (CSV first? All simultaneously?)
3. Any specific industries or data types to optimize for initially?
