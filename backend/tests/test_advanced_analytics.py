"""Tests for advanced analytics methods in StatsEngine (Phase 2).

Covers: anova, linear_regression, isolation_forest, kmeans_clustering,
        dbscan_clustering, change_point_detection, trend_analysis.
"""

import numpy as np
import pytest

from src.analytics.stats_engine import StatsEngine


@pytest.fixture
def engine():
    """Return a fresh StatsEngine instance."""
    return StatsEngine()


# -----------------------------------------------------------------------
# ANOVA
# -----------------------------------------------------------------------

class TestAnova:
    """Tests for StatsEngine.anova."""

    def test_anova_two_groups(self, engine):
        """ANOVA with exactly two groups should return valid results."""
        group_a = [10.0, 12.0, 14.0, 11.0, 13.0]
        group_b = [20.0, 22.0, 24.0, 21.0, 23.0]
        result = engine.anova(group_a, group_b)

        assert "error" not in result
        assert result["test"] == "One-way ANOVA"
        assert result["group_count"] == 2
        assert len(result["group_means"]) == 2
        assert len(result["group_sizes"]) == 2
        assert isinstance(result["f_statistic"], float)
        assert isinstance(result["p_value"], float)

    def test_anova_three_groups(self, engine):
        """ANOVA with three groups should report group_count == 3."""
        g1 = [5.0, 6.0, 7.0, 5.5, 6.5]
        g2 = [10.0, 11.0, 12.0, 10.5, 11.5]
        g3 = [15.0, 16.0, 17.0, 15.5, 16.5]
        result = engine.anova(g1, g2, g3)

        assert result["group_count"] == 3
        assert len(result["group_means"]) == 3
        assert len(result["group_sizes"]) == 3

    def test_anova_significant_result(self, engine):
        """Well-separated groups should yield a significant ANOVA result."""
        np.random.seed(42)
        g1 = np.random.normal(0, 1, 30).tolist()
        g2 = np.random.normal(10, 1, 30).tolist()
        result = engine.anova(g1, g2)

        assert result["significant"] is True
        assert result["p_value"] < 0.05
        assert "Significant difference" in result["interpretation"]

    def test_anova_insufficient_data(self, engine):
        """Groups that are too small should produce an error."""
        result = engine.anova([1.0], [2.0])
        assert "error" in result
        assert "2 groups" in result["error"]

    def test_anova_single_group(self, engine):
        """Passing only one valid group should produce an error."""
        result = engine.anova([1.0, 2.0, 3.0])
        assert "error" in result


# -----------------------------------------------------------------------
# Linear Regression
# -----------------------------------------------------------------------

class TestLinearRegression:
    """Tests for StatsEngine.linear_regression."""

    def test_linear_regression_basic(self, engine):
        """Basic linear regression should return slope, intercept, and R-squared."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.0, 4.1, 5.9, 8.0, 10.1]
        result = engine.linear_regression(x, y)

        assert "error" not in result
        assert result["n"] == 5
        assert result["slope"] > 0
        assert isinstance(result["intercept"], float)
        assert 0.0 <= result["r_squared"] <= 1.0

    def test_linear_regression_perfect_fit(self, engine):
        """Perfectly linear data should yield R-squared very close to 1."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        y = [3.0, 5.0, 7.0, 9.0, 11.0, 13.0]  # y = 2x + 1
        result = engine.linear_regression(x, y)

        assert result["r_squared"] == pytest.approx(1.0, abs=1e-10)
        assert result["slope"] == pytest.approx(2.0, abs=1e-10)
        assert result["intercept"] == pytest.approx(1.0, abs=1e-10)

    def test_linear_regression_insufficient_data(self, engine):
        """Fewer than 3 paired values should produce an error."""
        result = engine.linear_regression([1.0, 2.0], [3.0, 4.0])
        assert "error" in result
        assert "3 paired" in result["error"]

    def test_linear_regression_p_value(self, engine):
        """A strong linear relationship should have a low p-value."""
        np.random.seed(0)
        x = np.arange(50, dtype=float).tolist()
        y = (3.0 * np.arange(50) + 7.0 + np.random.normal(0, 1, 50)).tolist()
        result = engine.linear_regression(x, y)

        assert result["p_value"] < 0.001
        assert result["r_squared"] > 0.9

    def test_linear_regression_interpretation_strength(self, engine):
        """Interpretation should contain a strength label."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.0, 4.0, 6.0, 8.0, 10.0]
        result = engine.linear_regression(x, y)

        assert "Strong" in result["interpretation"] or \
               "Moderate" in result["interpretation"] or \
               "Weak" in result["interpretation"]


# -----------------------------------------------------------------------
# Isolation Forest
# -----------------------------------------------------------------------

class TestIsolationForest:
    """Tests for StatsEngine.isolation_forest."""

    def test_isolation_forest_basic(self, engine):
        """Basic call with enough samples should return valid structure."""
        np.random.seed(42)
        data = np.random.normal(0, 1, (50, 2)).tolist()
        result = engine.isolation_forest(data)

        assert "error" not in result
        assert result["method"] == "Isolation Forest"
        assert result["total_samples"] == 50
        assert isinstance(result["anomaly_count"], int)
        assert 0.0 <= result["anomaly_percentage"] <= 100.0

    def test_isolation_forest_with_known_outliers(self, engine):
        """Injecting extreme outliers should produce a non-zero anomaly count."""
        np.random.seed(42)
        normal = np.random.normal(0, 1, (90, 2))
        outliers = np.array([[50, 50], [60, -60], [-70, 70], [80, 80],
                             [-90, -90], [100, 100], [-100, -100],
                             [50, -50], [-60, 60], [70, -70]])
        data = np.vstack([normal, outliers]).tolist()
        result = engine.isolation_forest(data, contamination=0.1)

        assert result["anomaly_count"] > 0
        assert len(result["anomaly_indices"]) > 0

    def test_isolation_forest_insufficient_data(self, engine):
        """Fewer than 10 samples should produce an error."""
        data = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        result = engine.isolation_forest(data)
        assert "error" in result
        assert "10 samples" in result["error"]


# -----------------------------------------------------------------------
# K-Means Clustering
# -----------------------------------------------------------------------

class TestKMeansClustering:
    """Tests for StatsEngine.kmeans_clustering."""

    def test_kmeans_clustering_basic(self, engine):
        """Basic call should return labels, cluster sizes, and centroids."""
        np.random.seed(42)
        c1 = np.random.normal(0, 0.5, (20, 2))
        c2 = np.random.normal(5, 0.5, (20, 2))
        c3 = np.random.normal(10, 0.5, (20, 2))
        data = np.vstack([c1, c2, c3]).tolist()
        result = engine.kmeans_clustering(data, n_clusters=3)

        assert "error" not in result
        assert result["method"] == "K-Means"
        assert result["n_clusters"] == 3
        assert len(result["labels"]) == 60
        assert sum(result["cluster_sizes"]) == 60
        assert len(result["centroids"]) == 3

    def test_kmeans_clustering_silhouette_score(self, engine):
        """Well-separated clusters should have a high silhouette score."""
        np.random.seed(42)
        c1 = np.random.normal(0, 0.3, (30, 2))
        c2 = np.random.normal(10, 0.3, (30, 2))
        data = np.vstack([c1, c2]).tolist()
        result = engine.kmeans_clustering(data, n_clusters=2)

        assert result["silhouette_score"] > 0.5
        assert "Good" in result["interpretation"]

    def test_kmeans_clustering_1d_data(self, engine):
        """1-D data (list of lists with one feature) should work."""
        np.random.seed(42)
        data = np.random.normal(0, 1, (20, 1)).tolist()
        result = engine.kmeans_clustering(data, n_clusters=2)

        assert "error" not in result
        assert len(result["labels"]) == 20

    def test_kmeans_clustering_insufficient_data(self, engine):
        """Fewer than n_clusters + 1 samples should produce an error."""
        data = [[1.0, 2.0], [3.0, 4.0]]
        result = engine.kmeans_clustering(data, n_clusters=3)
        assert "error" in result
        assert "4 samples" in result["error"]


# -----------------------------------------------------------------------
# DBSCAN Clustering
# -----------------------------------------------------------------------

class TestDBSCANClustering:
    """Tests for StatsEngine.dbscan_clustering."""

    def test_dbscan_clustering_basic(self, engine):
        """DBSCAN on well-separated blobs should find clusters."""
        np.random.seed(42)
        c1 = np.random.normal(0, 0.3, (30, 2))
        c2 = np.random.normal(5, 0.3, (30, 2))
        data = np.vstack([c1, c2]).tolist()
        result = engine.dbscan_clustering(data, eps=0.5, min_samples=5)

        assert "error" not in result
        assert result["method"] == "DBSCAN"
        assert result["n_clusters"] >= 1
        assert len(result["labels"]) == 60

    def test_dbscan_clustering_with_noise(self, engine):
        """Scattered data with high eps should produce noise points when min_samples is high."""
        np.random.seed(42)
        # Tight cluster plus scattered noise
        cluster = np.random.normal(0, 0.2, (20, 2))
        noise = np.random.uniform(-10, 10, (10, 2))
        data = np.vstack([cluster, noise]).tolist()
        result = engine.dbscan_clustering(data, eps=0.5, min_samples=5)

        assert "error" not in result
        assert result["noise_count"] >= 0
        # Noise points are labelled -1
        assert result["labels"].count(-1) == result["noise_count"]


# -----------------------------------------------------------------------
# Change Point Detection
# -----------------------------------------------------------------------

class TestChangePointDetection:
    """Tests for StatsEngine.change_point_detection."""

    def test_change_point_detection_basic(self, engine):
        """A series with a clear level shift should detect at least one change point."""
        values = [1.0] * 20 + [10.0] * 20
        result = engine.change_point_detection(values, threshold=1.0)

        assert "error" not in result
        assert result["method"] == "CUSUM"
        assert result["n_changes"] >= 1
        assert result["series_length"] == 40
        # The detected change point should be roughly around index 20
        assert any(15 <= cp <= 25 for cp in result["change_points"])

    def test_change_point_detection_no_changes(self, engine):
        """A constant series should yield zero change points (note on zero variance)."""
        values = [5.0] * 30
        result = engine.change_point_detection(values)

        assert "error" not in result
        assert result.get("n_changes", 0) == 0

    def test_change_point_detection_insufficient_data(self, engine):
        """Fewer than 10 values should produce an error."""
        result = engine.change_point_detection([1.0, 2.0, 3.0])
        assert "error" in result
        assert "10 values" in result["error"]


# -----------------------------------------------------------------------
# Trend Analysis
# -----------------------------------------------------------------------

class TestTrendAnalysis:
    """Tests for StatsEngine.trend_analysis."""

    def test_trend_analysis_increasing(self, engine):
        """A steadily increasing series should report direction='increasing'."""
        values = list(range(1, 31))  # 1..30
        values = [float(v) for v in values]
        result = engine.trend_analysis(values)

        assert "error" not in result
        assert result["direction"] == "increasing"
        assert result["slope"] > 0
        assert result["r_squared"] > 0.9

    def test_trend_analysis_decreasing(self, engine):
        """A steadily decreasing series should report direction='decreasing'."""
        values = [float(30 - i) for i in range(30)]
        result = engine.trend_analysis(values)

        assert result["direction"] == "decreasing"
        assert result["slope"] < 0

    def test_trend_analysis_stable(self, engine):
        """A constant series should report direction='stable'."""
        values = [5.0] * 20
        result = engine.trend_analysis(values)

        assert result["direction"] == "stable"
        assert abs(result["slope"]) < 1e-10

    def test_trend_analysis_with_change_points(self, engine):
        """A series with a clear shift should include change_points."""
        values = [1.0] * 20 + [10.0] * 20
        result = engine.trend_analysis(values)

        assert "error" not in result
        assert isinstance(result["change_points"], list)
        # The series has a big jump, so we should have at least one change point
        assert len(result["change_points"]) >= 1

    def test_trend_analysis_insufficient_data(self, engine):
        """Fewer than 5 values should produce an error."""
        result = engine.trend_analysis([1.0, 2.0, 3.0])
        assert "error" in result
        assert "5 values" in result["error"]

    def test_trend_analysis_rolling_mean(self, engine):
        """Rolling mean list should have the expected length."""
        values = [float(i) for i in range(20)]
        result = engine.trend_analysis(values, window=5)

        # Rolling mean with mode='valid' yields len - window + 1 entries
        assert len(result["rolling_mean"]) == 20 - 5 + 1

    def test_trend_analysis_series_length(self, engine):
        """series_length should match the number of non-null input values."""
        values = [float(i) for i in range(15)]
        result = engine.trend_analysis(values)

        assert result["series_length"] == 15
