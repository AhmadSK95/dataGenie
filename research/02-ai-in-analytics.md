# AI in Analytics Research

## 1. AI Techniques — Maturity Assessment

| Capability | Maturity | Notes |
|---|---|---|
| Anomaly Detection | **High** | Production-grade; LLM-augmented explanations emerging |
| Automated Data Cleaning | **Medium-High** | Good at dedup/formatting; domain-specific still needs humans |
| Automated EDA/Profiling | **High** | YData-Profiling, Sweetviz are mature for structured data |
| Predictive Analytics | **Medium-High** | Works well with clean data; governance gaps remain |
| Text-to-SQL / NL Querying | **Medium** | 55-87% on benchmarks; drops to 10-21% on enterprise complexity |
| Schema Inference | **Medium-Low** | LLM + multi-agent promising but not production-reliable |
| Column Semantics Detection | **Medium-Low** | AdaTyper, GNN approaches emerging; ambiguous columns hard |
| Relationship Detection | **Low-Medium** | Statistical + LLM approaches in research; production tools scarce |
| Automated Insight Generation | **Low-Medium** | Shallow without semantic layer and governance |
| PDF Table Extraction | **Medium** | 75-98% on simple; ~50% on complex; unsolved at scale |
| Explainability for Business | **Medium** | SHAP/LIME mature but translation to business users is the gap |
| AI Transparency (CoT) | **Low-Medium** | Reasoning traces exist but not always faithful |

---

## 2. Natural Language to Analytics

### Text-to-SQL Benchmarks

| Benchmark | Model | Accuracy |
|-----------|-------|----------|
| Spider 1.0 | GPT-4o | 86.6% |
| Spider 1.0 | Best leaderboard | 91.2% |
| Spider 2.0 (enterprise-realistic) | GPT-4o | 10.1% |
| Spider 2.0 | o1-preview agent | 21.3% |
| BIRD (realistic) | GPT-4 | 54.89% |
| BIRD | Fine-tuned GPT-4o | 71.83% |

**Key insight**: The gap between Spider 1.0 (86-91%) and Spider 2.0 (10-21%) reveals what benchmarks miss — complex schemas, enterprise-scale databases, multiple SQL dialects, multi-step reasoning.

### Product Approaches

**ThoughtSpot Sage/Spotter**: NLP + patented search tech. Patent-pending human-in-the-loop feedback. Requires in-house data prep expertise.

**ChatGPT Code Interpreter**: Python in sandbox against uploads (up to 100MB). 60-second timeout. No persistent DB connections. No domain context.

**Julius AI**: AI writes code that analyzes data. "Accurate enough for 90% of typical business needs." Struggles with large/complex datasets.

**PandasAI**: Best for lightweight, repetitive queries on clean data. Black box — no code output with answers. Can't handle complex joins.

**Vanna AI**: Open-source RAG for text-to-SQL. Accuracy tied to training data quality. ~50% accuracy without close matches.

### Failure Modes
- AI references non-existent columns/tables (hallucinated schema)
- Syntactically valid but semantically wrong queries (most dangerous)
- Without sufficient schema context, LLMs produce wrong queries
- GPT alone generates simplistic SQL from natural language

### The Semantic Layer Solution
- dbt Semantic Layer centralizes metric definitions
- 86% of analytics leaders agree AI outputs are only as good as data inputs
- Enriching LLMs with business context reduces hallucinations significantly

---

## 3. Explainability and Transparency

### Current Frameworks
- **SHAP**: Feature attribution via Shapley values. Gold standard for tabular data. Global + local.
- **LIME**: Local surrogate models. Faster but less grounded than SHAP.
- **Counterfactual**: "What would need to change?" Useful in credit/hiring.
- **Attention Visualization**: Which tokens/features the model focused on.

### What Business Users Actually Want
- Predictions with confidence levels and clear reasons
- Visual dashboards translating insights to actionable understanding
- Simple "why" explanations in business terms, not jargon
- Ability to trust but verify — see methodology, not just result
- Compliance/audit transparency

### What ML Engineers Build Instead
- Feature importance scores and SHAP values (users can't interpret)
- AUC, F1, precision/recall (no business meaning)
- Technical model cards and documentation

### Chain-of-Thought Transparency
- Reasoning models produce explicit traces but research shows they are NOT always faithful
- Can systematically misrepresent actual reasoning
- Creates illusion of transparency — critical limitation for analytics

### Regulatory Pressure
- EU AI Act and US regulations making explainability mandatory in high-stakes domains
- By 2026, explainability is a cornerstone of responsible AI, not an afterthought

---

## 4. Data Understanding Capabilities

### Schema Inference
- SchemaAgent (2025): multi-agent LLM framework for collaborative schema generation
- LLMs + RAG for schema alignment (matching columns between disparate models)
- Can reduce development time by 80%+ but accuracy varies by domain

### Column Semantics Detection
- AdaTyper: weak supervision for adaptive semantic type detection
- GNNs applied to semantic type detection (PAKDD 2024)
- Can identify same-entity columns with different names (e.g., "cust_id" = "customer_number")
- Still struggles with ambiguous columns (numbers that could be zip codes, IDs, or quantities)

### Relationship Detection
- Statistical analysis + LLMs to detect constraints and candidate relationships
- Foreign key detection and join path inference remain challenging without explicit metadata

### Data Quality Assessment
- YData-Profiling: comprehensive reports (stats, distributions, correlations, missing values)
- Sweetviz: visual summaries with dataset comparison
- Handle structured data well but lack deep semantic understanding of business context

---

## 5. Multi-Format Data Ingestion

### CSV
- **Hard problems**: Delimiter inconsistency, encoding issues, date format ambiguity (01-04-2024 = Jan 4 or Apr 1?), mixed types within columns, metadata headers before data
- 65% of companies still use manual Excel methods to scrub CSV data

### Excel (Multi-Sheet, Formatted)
- **Hard problems**: Hidden rows, merged cells, mixed types, unresolved formulas, visual cues carrying structural meaning, hierarchical headers, interrelated sheets
- AI tools like TableFlow and LLMWhisperer can now handle merged cells, formatting inconsistencies, irregular layouts
- Flattening hierarchical columns remains a core challenge

### PDF (Tables and Unstructured)
- **Hard problems**: Unselectable text, tables without tags, complex layouts, OCR integration, handwritten text, multi-column docs, scanned vs native
- Benchmark 2025: Docling 97.9% on complex tables; Unstructured 100% simple but 75% complex
- Best tools: ~50% accuracy on scientific paper tables
- Perfect PDF table extraction remains **unsolved**

### Database Connections
- ThoughtSpot: connects directly with semantic layer
- ChatGPT: no persistent DB connection
- Vanna AI: connects but never sends DB contents to LLM (security-first)
- Main challenge: providing schema + business context without exposing sensitive data

---

## 6. Limitations and Failure Modes

### Hallucinated Insights
- Leading models: 1-3% hallucination on benchmarks, 10-20%+ on domain-specific
- Reasoning models (o3): 33-51% hallucination on open-ended factual benchmarks
- 47% of enterprise AI users made major decisions based on hallucinated content (2024)
- 76% of enterprises now include human-in-the-loop

### Trust Issues
- AI analytics can be **confidently wrong**
- Text-to-SQL tools "sometimes confidently make things up" without business context
- $12.9M average annual cost per org from poor data quality feeding AI

### Mitigation Strategies
1. Semantic layers providing shared business context
2. Human-in-the-loop validation
3. RAG architectures grounding generation in actual schema docs
4. Confidence scoring on outputs
5. Code/SQL transparency for expert verification
6. Feedback loops that improve accuracy from human corrections
