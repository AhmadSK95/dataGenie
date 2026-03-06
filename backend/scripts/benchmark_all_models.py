#!/usr/bin/env python3
"""Multi-Model Benchmark — Tests all Ollama models + cloud providers.

Tests each model on:
  1. Intent classification accuracy (8 questions)
  2. QueryPlan generation quality (SQL validity, column accuracy, table reference)
  3. Structured output parse success rate
  4. Response latency

Usage:
    cd backend && source .venv/bin/activate
    python scripts/benchmark_all_models.py
"""

import asyncio
import json
import sys
import time
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("DATA_DIR", str(Path(__file__).resolve().parent.parent / "data"))

from src.llm.providers import ClaudeProvider, OpenAIProvider, OllamaProvider
from src.llm.validators import OutputValidator
from src.llm.prompts import INTENT_CLASSIFICATION_PROMPT, QUERY_PLANNING_PROMPT
from src.models.schemas import IntentResult, QueryPlan, ThoughtAction
from src.core.config import settings

# ─── Config ──────────────────────────────────────────────────────

SCHEMA_SUMMARY = "order_id (VARCHAR), product (VARCHAR), region (VARCHAR), revenue (FLOAT), quantity (INT), date (DATE)"
SCHEMA_COLUMNS = ["order_id", "product", "region", "revenue", "quantity", "date"]
VIEW_NAME = "ds_benchmark_main"

BENCHMARK_QUESTIONS = [
    ("What is the average revenue?", "query"),
    ("Tell me about this dataset", "explain_dataset"),
    ("Find anomalies in revenue", "anomaly_detection"),
    ("Show revenue by region as a bar chart", "query"),
    ("Compare revenue across products", "query"),
    ("What is the trend in revenue over time?", "trend_analysis"),
    ("Which region has the highest quantity?", "query"),
    ("What is the correlation between revenue and quantity?", "query"),
]

OLLAMA_MODELS = [
    "llama3.1:8b",
    "llama3.2:latest",
    "mistral:7b",
    "qwen2.5:7b-instruct",
    "qwen2.5:14b-instruct",
]


# ─── Result Types ────────────────────────────────────────────────

@dataclass
class TestResult:
    question: str
    expected: str
    actual: str
    correct: bool
    confidence: float
    latency_ms: float
    error: str = ""


@dataclass
class PlanResult:
    question: str
    sql: str
    valid: bool
    issues: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    error: str = ""


@dataclass
class ModelReport:
    name: str
    provider_type: str  # "claude", "openai", "ollama"
    available: bool = True
    intent_results: list[TestResult] = field(default_factory=list)
    plan_results: list[PlanResult] = field(default_factory=list)
    struct_parse_ok: int = 0
    struct_parse_fail: int = 0
    struct_errors: list[str] = field(default_factory=list)

    @property
    def intent_accuracy(self) -> float:
        if not self.intent_results:
            return 0
        return sum(r.correct for r in self.intent_results) / len(self.intent_results) * 100

    @property
    def avg_confidence(self) -> float:
        confs = [r.confidence for r in self.intent_results if r.confidence > 0]
        return sum(confs) / len(confs) if confs else 0

    @property
    def plan_validity(self) -> float:
        if not self.plan_results:
            return 0
        return sum(r.valid for r in self.plan_results) / len(self.plan_results) * 100

    @property
    def avg_intent_latency(self) -> float:
        lats = [r.latency_ms for r in self.intent_results if r.latency_ms > 0]
        return sum(lats) / len(lats) if lats else 0

    @property
    def avg_plan_latency(self) -> float:
        lats = [r.latency_ms for r in self.plan_results if r.latency_ms > 0]
        return sum(lats) / len(lats) if lats else 0

    @property
    def struct_success_rate(self) -> float:
        total = self.struct_parse_ok + self.struct_parse_fail
        return self.struct_parse_ok / total * 100 if total else 0


# ─── Benchmark Core ──────────────────────────────────────────────

async def test_intent(provider, questions) -> list[TestResult]:
    results = []
    for question, expected in questions:
        start = time.monotonic()
        try:
            result = await provider.complete_structured(
                messages=[
                    {"role": "system", "content": INTENT_CLASSIFICATION_PROMPT},
                    {"role": "user", "content": f"Dataset columns: {SCHEMA_SUMMARY}\n\nUser message: {question}"},
                ],
                response_model=IntentResult,
            )
            ms = (time.monotonic() - start) * 1000
            results.append(TestResult(
                question=question, expected=expected,
                actual=result.intent, correct=(result.intent == expected),
                confidence=result.confidence, latency_ms=round(ms, 1),
            ))
        except Exception as e:
            ms = (time.monotonic() - start) * 1000
            results.append(TestResult(
                question=question, expected=expected,
                actual="ERROR", correct=False, confidence=0,
                latency_ms=round(ms, 1), error=str(e)[:150],
            ))
    return results


async def test_plans(provider, questions) -> list[PlanResult]:
    query_qs = [(q, e) for q, e in questions if e == "query"]
    results = []
    for question, _ in query_qs:
        start = time.monotonic()
        try:
            prompt = f"Table name for SQL: {VIEW_NAME}\n\nSchema:\n{SCHEMA_SUMMARY}\n\nUser question: {question}"
            plan = await provider.complete_structured(
                messages=[
                    {"role": "system", "content": QUERY_PLANNING_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                response_model=QueryPlan,
            )
            ms = (time.monotonic() - start) * 1000
            is_valid, issues = OutputValidator.validate_query_plan(plan, SCHEMA_COLUMNS, VIEW_NAME)
            results.append(PlanResult(
                question=question, sql=plan.sql[:200] if plan.sql else "",
                valid=is_valid, issues=issues, latency_ms=round(ms, 1),
            ))
        except Exception as e:
            ms = (time.monotonic() - start) * 1000
            results.append(PlanResult(
                question=question, sql="", valid=False,
                issues=[str(e)[:150]], latency_ms=round(ms, 1), error=str(e)[:150],
            ))
    return results


async def test_structured_parse(provider) -> tuple[int, int, list[str]]:
    """Test parsing IntentResult and ThoughtAction. Returns (ok, fail, errors)."""
    ok, fail, errors = 0, 0, []
    for model_cls, prompt in [
        (IntentResult, INTENT_CLASSIFICATION_PROMPT),
        (ThoughtAction, "You are analyzing data. Either pick a tool or give a final answer."),
    ]:
        try:
            await provider.complete_structured(
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": "What is the average revenue?"},
                ],
                response_model=model_cls,
            )
            ok += 1
        except Exception as e:
            fail += 1
            errors.append(f"{model_cls.__name__}: {str(e)[:120]}")
    return ok, fail, errors


async def benchmark_model(name: str, provider, provider_type: str) -> ModelReport:
    report = ModelReport(name=name, provider_type=provider_type)

    # Check availability
    try:
        avail = await provider.test_connection()
        if not avail:
            report.available = False
            return report
    except Exception:
        report.available = False
        return report

    print(f"\n  [{name}] Intent classification (8 questions)...")
    report.intent_results = await test_intent(provider, BENCHMARK_QUESTIONS)

    print(f"  [{name}] Query plan generation (5 queries)...")
    report.plan_results = await test_plans(provider, BENCHMARK_QUESTIONS)

    print(f"  [{name}] Structured output parsing...")
    ok, fail, errs = await test_structured_parse(provider)
    report.struct_parse_ok = ok
    report.struct_parse_fail = fail
    report.struct_errors = errs

    return report


# ─── Report ──────────────────────────────────────────────────────

def print_report(reports: list[ModelReport]):
    print("\n")
    print("=" * 110)
    print("  CROSS-PROVIDER / MULTI-MODEL BENCHMARK REPORT")
    print("=" * 110)

    # Summary table
    print(f"\n{'Model':<28} {'Type':<8} {'Avail':<7} {'Intent%':<9} {'Conf':<7} {'Plan%':<8} {'Parse%':<8} {'IntentMs':<10} {'PlanMs':<10}")
    print("─" * 110)

    for r in reports:
        if not r.available:
            print(f"{r.name:<28} {r.provider_type:<8} {'NO':<7} {'—':<9} {'—':<7} {'—':<8} {'—':<8} {'—':<10} {'—':<10}")
            continue
        print(
            f"{r.name:<28} {r.provider_type:<8} {'YES':<7} "
            f"{r.intent_accuracy:>5.0f}%   {r.avg_confidence:>5.2f}  "
            f"{r.plan_validity:>5.0f}%  {r.struct_success_rate:>5.0f}%  "
            f"{r.avg_intent_latency:>7.0f}ms {r.avg_plan_latency:>7.0f}ms"
        )

    # Per-model details
    for r in reports:
        if not r.available:
            continue

        print(f"\n{'─'*80}")
        print(f"  {r.name} ({r.provider_type})")
        print(f"{'─'*80}")

        print(f"\n  Intent Classification — {r.intent_accuracy:.0f}% accuracy, avg confidence {r.avg_confidence:.2f}")
        for t in r.intent_results:
            tag = "PASS" if t.correct else "FAIL"
            err = f"  ERR: {t.error[:60]}" if t.error else ""
            print(f"    [{tag}] {t.question:<52} exp={t.expected:<18} got={t.actual:<18} c={t.confidence:.2f} {t.latency_ms:>7.0f}ms{err}")

        if r.plan_results:
            print(f"\n  QueryPlan Generation — {r.plan_validity:.0f}% valid")
            for p in r.plan_results:
                tag = "PASS" if p.valid else "FAIL"
                print(f"    [{tag}] {p.question:<52} {p.latency_ms:>7.0f}ms")
                if p.sql:
                    sql_oneline = " ".join(p.sql.split())[:100]
                    print(f"          SQL: {sql_oneline}")
                if p.issues:
                    print(f"          Issues: {', '.join(p.issues[:3])}")

        if r.struct_errors:
            print(f"\n  Structured Parse Errors:")
            for e in r.struct_errors:
                print(f"    - {e}")

    # Ranking
    available = [r for r in reports if r.available]
    if available:
        print(f"\n{'='*110}")
        print("  RANKINGS")
        print(f"{'='*110}")

        by_intent = sorted(available, key=lambda r: (-r.intent_accuracy, -r.avg_confidence))
        print(f"\n  By Intent Accuracy:")
        for i, r in enumerate(by_intent, 1):
            print(f"    {i}. {r.name:<28} {r.intent_accuracy:.0f}% (conf: {r.avg_confidence:.2f})")

        by_plan = sorted(available, key=lambda r: -r.plan_validity)
        print(f"\n  By QueryPlan Validity:")
        for i, r in enumerate(by_plan, 1):
            print(f"    {i}. {r.name:<28} {r.plan_validity:.0f}%")

        by_speed = sorted(available, key=lambda r: r.avg_intent_latency if r.avg_intent_latency > 0 else 99999)
        print(f"\n  By Speed (intent latency):")
        for i, r in enumerate(by_speed, 1):
            print(f"    {i}. {r.name:<28} {r.avg_intent_latency:.0f}ms avg")

    print()


def save_json(reports: list[ModelReport], path: str):
    data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "models": [],
    }
    for r in reports:
        data["models"].append({
            "name": r.name,
            "provider_type": r.provider_type,
            "available": r.available,
            "scores": {
                "intent_accuracy": round(r.intent_accuracy, 1),
                "avg_confidence": round(r.avg_confidence, 3),
                "plan_validity": round(r.plan_validity, 1),
                "struct_success_rate": round(r.struct_success_rate, 1),
                "avg_intent_latency_ms": round(r.avg_intent_latency, 1),
                "avg_plan_latency_ms": round(r.avg_plan_latency, 1),
            },
            "intent_results": [asdict(t) for t in r.intent_results],
            "plan_results": [asdict(p) for p in r.plan_results],
            "struct_errors": r.struct_errors,
        })
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"JSON report saved to: {path}")


# ─── Main ────────────────────────────────────────────────────────

async def main():
    reports: list[ModelReport] = []

    print("=" * 60)
    print("  MULTI-MODEL BENCHMARK")
    print("  Cloud: Claude Sonnet, GPT-4o")
    print(f"  Local: {', '.join(OLLAMA_MODELS)}")
    print("=" * 60)

    # Cloud: Claude
    if settings.anthropic_api_key:
        print(f"\n>>> Claude ({settings.claude_model})")
        provider = ClaudeProvider(api_key=settings.anthropic_api_key, default_model=settings.claude_model)
        report = await benchmark_model(f"claude/{settings.claude_model}", provider, "claude")
        reports.append(report)
    else:
        print("\n>>> Claude — SKIPPED (no API key)")

    # Cloud: OpenAI
    if settings.openai_api_key:
        print(f"\n>>> OpenAI ({settings.openai_model})")
        provider = OpenAIProvider(api_key=settings.openai_api_key, default_model=settings.openai_model)
        report = await benchmark_model(f"openai/{settings.openai_model}", provider, "openai")
        reports.append(report)
    else:
        print("\n>>> OpenAI — SKIPPED (no API key)")

    # Local: Each Ollama model
    for model_name in OLLAMA_MODELS:
        print(f"\n>>> Ollama: {model_name}")
        provider = OllamaProvider(
            base_url=settings.ollama_base_url,
            default_model=model_name,
            timeout_seconds=120,
            structured_timeout_seconds=180,
        )
        report = await benchmark_model(f"ollama/{model_name}", provider, "ollama")
        reports.append(report)

    print_report(reports)
    save_json(reports, "data/benchmark_all_models.json")


if __name__ == "__main__":
    asyncio.run(main())
