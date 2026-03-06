"""Tests for the confidence scoring algorithm.

Product essentials tested:
- Confidence scores are within 0-100 range
- High-quality data + simple method = high confidence
- Low-quality data = lower confidence
- Small sample sizes = lower confidence
- Explanations are meaningful and match the score
- All three factors (quality, method, sample) contribute correctly
"""

import pytest

from src.explainability.confidence import METHOD_CONFIDENCE, compute_confidence


class TestConfidenceScoring:
    """Confidence scores must be mathematically correct and meaningful."""

    def test_score_in_valid_range(self):
        """Confidence score should always be between 0 and 100."""
        score = compute_confidence(
            method="descriptive_groupby",
            total_rows=1000,
            result_rows=100,
            null_count=0,
            data_quality_score=90.0,
        )

        assert 0 <= score.overall <= 100

    def test_high_confidence_for_simple_clean_query(self):
        """Clean data + simple aggregation + large sample = high confidence."""
        score = compute_confidence(
            method="descriptive_groupby",
            total_rows=10000,
            result_rows=5000,
            null_count=0,
            data_quality_score=95.0,
        )

        assert score.overall >= 80
        assert "High confidence" in score.explanation

    def test_low_confidence_for_complex_small_sample(self):
        """Complex method + small sample + low quality = low confidence."""
        score = compute_confidence(
            method="clustering_kmeans",
            total_rows=20,
            result_rows=5,
            null_count=10,
            data_quality_score=40.0,
        )

        assert score.overall < 60

    def test_quality_factor_reflects_nulls(self):
        """More nulls should reduce the data quality factor."""
        clean = compute_confidence(
            method="descriptive_stats",
            total_rows=100,
            result_rows=100,
            null_count=0,
            data_quality_score=90.0,
        )
        dirty = compute_confidence(
            method="descriptive_stats",
            total_rows=100,
            result_rows=100,
            null_count=50,
            data_quality_score=90.0,
        )

        assert clean.data_quality_factor > dirty.data_quality_factor
        assert clean.overall > dirty.overall

    def test_method_factor_hierarchy(self):
        """Simpler methods should have higher method confidence than complex ones."""
        simple = compute_confidence(
            method="descriptive_groupby",
            total_rows=1000,
            result_rows=100,
            null_count=0,
            data_quality_score=90.0,
        )
        complex_ = compute_confidence(
            method="clustering_kmeans",
            total_rows=1000,
            result_rows=100,
            null_count=0,
            data_quality_score=90.0,
        )

        assert simple.method_fit_factor > complex_.method_fit_factor

    def test_sample_size_tiers(self):
        """Larger samples should produce higher sample size factors."""
        large = compute_confidence(
            method="descriptive_stats",
            total_rows=10000,
            result_rows=5000,
            null_count=0,
            data_quality_score=90.0,
        )
        small = compute_confidence(
            method="descriptive_stats",
            total_rows=10000,
            result_rows=5,
            null_count=0,
            data_quality_score=90.0,
        )

        assert large.sample_size_factor > small.sample_size_factor

    def test_unknown_method_gets_default(self):
        """Unknown method names should use a default confidence baseline."""
        score = compute_confidence(
            method="some_unknown_method",
            total_rows=1000,
            result_rows=100,
            null_count=0,
            data_quality_score=90.0,
        )

        assert score.method_fit_factor == 0.70  # default

    def test_zero_rows_handled(self):
        """Zero total rows should not crash."""
        score = compute_confidence(
            method="descriptive_stats",
            total_rows=0,
            result_rows=0,
            null_count=0,
            data_quality_score=0.0,
        )

        assert 0 <= score.overall <= 100

    def test_explanation_contains_context(self):
        """Explanation should mention confidence level."""
        high = compute_confidence(
            method="descriptive_groupby",
            total_rows=10000,
            result_rows=5000,
            null_count=0,
            data_quality_score=95.0,
        )

        assert "confidence" in high.explanation.lower()

    def test_all_methods_have_confidence(self):
        """All defined methods should produce valid scores."""
        for method_name in METHOD_CONFIDENCE:
            score = compute_confidence(
                method=method_name,
                total_rows=500,
                result_rows=100,
                null_count=5,
                data_quality_score=85.0,
            )
            assert 0 <= score.overall <= 100, f"Method {method_name} produced invalid score"

    def test_factors_are_populated(self):
        """All three factors should be populated in the result."""
        score = compute_confidence(
            method="descriptive_groupby",
            total_rows=1000,
            result_rows=100,
            null_count=10,
            data_quality_score=85.0,
        )

        assert score.data_quality_factor > 0
        assert score.method_fit_factor > 0
        assert score.sample_size_factor > 0
