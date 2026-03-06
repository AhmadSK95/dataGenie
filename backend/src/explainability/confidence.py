"""Confidence scoring for analytical answers."""

from src.models.schemas import ConfidenceScore


# Method confidence baselines
METHOD_CONFIDENCE: dict[str, float] = {
    "descriptive_groupby": 0.95,
    "descriptive_stats": 0.95,
    "descriptive_filter": 0.95,
    "descriptive_topn": 0.95,
    "correlation_pearson": 0.85,
    "correlation_spearman": 0.85,
    "regression_linear": 0.75,
    "hypothesis_ttest": 0.80,
    "hypothesis_chi_square": 0.80,
    "hypothesis_anova": 0.80,
    "anomaly_iqr": 0.80,
    "anomaly_zscore": 0.80,
    "anomaly_isolation_forest": 0.70,
    "clustering_kmeans": 0.65,
    "clustering_dbscan": 0.65,
    "distribution_analysis": 0.85,
    "anova_oneway": 0.80,
    "trend_linear": 0.75,
    "change_point_detection": 0.70,
    "forecast_arima": 0.65,
    "forecast_classification": 0.65,
    "what_if_analysis": 0.60,
    "segmentation_kmeans": 0.65,
    "cross_table_join": 0.85,
}


def compute_confidence(
    method: str,
    total_rows: int,
    result_rows: int,
    null_count: int,
    data_quality_score: float,
) -> ConfidenceScore:
    """Compute a confidence score for an analytical answer.

    Factors:
    1. Data quality (nulls, quality score from profiling)
    2. Method appropriateness (simple aggregations = high, ML = lower)
    3. Sample size adequacy
    """
    # Factor 1: Data quality
    completeness = 1 - (null_count / total_rows) if total_rows > 0 else 0
    quality_factor = (data_quality_score / 100) * 0.5 + completeness * 0.5

    # Factor 2: Method fit
    method_factor = METHOD_CONFIDENCE.get(method, 0.70)

    # Factor 3: Sample size
    if result_rows >= 1000:
        size_factor = 1.0
    elif result_rows >= 100:
        size_factor = 0.9
    elif result_rows >= 30:
        size_factor = 0.75
    elif result_rows >= 10:
        size_factor = 0.5
    else:
        size_factor = 0.3

    # Weighted combination
    overall = (
        quality_factor * 0.35
        + method_factor * 0.35
        + size_factor * 0.30
    ) * 100

    # Generate explanation
    parts = []
    if overall >= 80:
        parts.append("High confidence")
    elif overall >= 60:
        parts.append("Moderate confidence")
    else:
        parts.append("Low confidence")

    if quality_factor > 0.8:
        parts.append("clean data")
    elif quality_factor < 0.5:
        parts.append("data quality concerns")

    if size_factor > 0.8:
        parts.append("adequate sample size")
    elif size_factor < 0.5:
        parts.append("small sample size")

    explanation = ": ".join([parts[0], ", ".join(parts[1:])]) if len(parts) > 1 else parts[0]

    return ConfidenceScore(
        overall=round(overall, 1),
        data_quality_factor=round(quality_factor, 3),
        method_fit_factor=round(method_factor, 3),
        sample_size_factor=round(size_factor, 3),
        explanation=explanation,
    )
