"""Statistical analysis engine — descriptive stats, correlation, hypothesis testing, clustering, trends, forecasting."""

from typing import Any

import numpy as np
import structlog
from scipy import stats as scipy_stats

logger = structlog.get_logger()


class StatsEngine:
    """Run statistical analyses on datasets."""

    def descriptive_stats(self, values: list[float | int]) -> dict[str, Any]:
        """Compute descriptive statistics for a numeric series."""
        arr = np.array([v for v in values if v is not None], dtype=float)
        if len(arr) == 0:
            return {"error": "No non-null values"}

        return {
            "count": len(arr),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "q25": float(np.percentile(arr, 25)),
            "q75": float(np.percentile(arr, 75)),
            "skewness": float(scipy_stats.skew(arr)) if len(arr) > 2 else 0.0,
            "kurtosis": float(scipy_stats.kurtosis(arr)) if len(arr) > 3 else 0.0,
            "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        }

    def correlation(
        self, values_a: list[float], values_b: list[float], method: str = "pearson"
    ) -> dict[str, Any]:
        """Compute correlation between two numeric series."""
        # Pair up and remove nulls
        pairs = [
            (a, b) for a, b in zip(values_a, values_b) if a is not None and b is not None
        ]
        if len(pairs) < 3:
            return {"error": "Insufficient non-null paired values (need at least 3)"}

        arr_a = np.array([p[0] for p in pairs], dtype=float)
        arr_b = np.array([p[1] for p in pairs], dtype=float)

        if method == "pearson":
            corr, p_value = scipy_stats.pearsonr(arr_a, arr_b)
        elif method == "spearman":
            corr, p_value = scipy_stats.spearmanr(arr_a, arr_b)
        else:
            return {"error": f"Unknown method: {method}"}

        strength = "strong" if abs(corr) > 0.7 else "moderate" if abs(corr) > 0.4 else "weak"

        return {
            "method": method,
            "coefficient": float(corr),
            "p_value": float(p_value),
            "strength": strength,
            "significant": bool(p_value < 0.05),
            "n": len(pairs),
        }

    def hypothesis_test(
        self,
        test_type: str,
        group_a: list[float],
        group_b: list[float] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run hypothesis tests."""
        arr_a = np.array([v for v in group_a if v is not None], dtype=float)

        if test_type == "ttest_ind" and group_b is not None:
            arr_b = np.array([v for v in group_b if v is not None], dtype=float)
            if len(arr_a) < 2 or len(arr_b) < 2:
                return {"error": "Each group needs at least 2 values"}
            stat, p_value = scipy_stats.ttest_ind(arr_a, arr_b)
            return {
                "test": "Independent t-test",
                "statistic": float(stat),
                "p_value": float(p_value),
                "significant": bool(p_value < 0.05),
                "group_a_mean": float(np.mean(arr_a)),
                "group_b_mean": float(np.mean(arr_b)),
                "interpretation": (
                    "The difference is statistically significant (p < 0.05)"
                    if p_value < 0.05
                    else "No statistically significant difference found (p >= 0.05)"
                ),
            }

        elif test_type == "ttest_1samp":
            pop_mean = kwargs.get("pop_mean", 0)
            if len(arr_a) < 2:
                return {"error": "Need at least 2 values"}
            stat, p_value = scipy_stats.ttest_1samp(arr_a, pop_mean)
            return {
                "test": "One-sample t-test",
                "statistic": float(stat),
                "p_value": float(p_value),
                "significant": bool(p_value < 0.05),
                "sample_mean": float(np.mean(arr_a)),
                "pop_mean": pop_mean,
            }

        elif test_type == "chi_square":
            if group_b is None:
                return {"error": "Chi-square requires two groups"}
            # For contingency table chi-square
            from scipy.stats import chi2_contingency

            observed = np.array([group_a, group_b])
            stat, p_value, dof, expected = chi2_contingency(observed)
            return {
                "test": "Chi-square test of independence",
                "statistic": float(stat),
                "p_value": float(p_value),
                "degrees_of_freedom": int(dof),
                "significant": bool(p_value < 0.05),
            }

        return {"error": f"Unknown test type: {test_type}"}

    def detect_anomalies(
        self, values: list[float], method: str = "iqr"
    ) -> dict[str, Any]:
        """Detect anomalies/outliers in a numeric series."""
        arr = np.array([v for v in values if v is not None], dtype=float)
        if len(arr) < 4:
            return {"error": "Need at least 4 values for anomaly detection"}

        anomaly_indices: list[int] = []
        anomaly_values: list[float] = []

        if method == "iqr":
            q1, q3 = np.percentile(arr, [25, 75])
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            for i, v in enumerate(arr):
                if v < lower or v > upper:
                    anomaly_indices.append(i)
                    anomaly_values.append(float(v))

            return {
                "method": "IQR (Interquartile Range)",
                "lower_bound": float(lower),
                "upper_bound": float(upper),
                "anomaly_count": len(anomaly_indices),
                "anomaly_percentage": round(len(anomaly_indices) / len(arr) * 100, 2),
                "anomaly_values": anomaly_values[:20],  # Limit output
            }

        elif method == "zscore":
            mean = np.mean(arr)
            std = np.std(arr, ddof=1)
            if std == 0:
                return {"method": "Z-score", "anomaly_count": 0, "note": "Zero variance"}
            z_scores = (arr - mean) / std
            threshold = 3.0
            for i, z in enumerate(z_scores):
                if abs(z) > threshold:
                    anomaly_indices.append(i)
                    anomaly_values.append(float(arr[i]))

            return {
                "method": "Z-score (threshold=3)",
                "anomaly_count": len(anomaly_indices),
                "anomaly_percentage": round(len(anomaly_indices) / len(arr) * 100, 2),
                "anomaly_values": anomaly_values[:20],
            }

        return {"error": f"Unknown method: {method}"}

    # === Advanced Analytics Methods (Phase 2) ===

    def anova(self, *groups: list[float]) -> dict[str, Any]:
        """One-way ANOVA across multiple groups."""
        cleaned = [np.array([v for v in g if v is not None], dtype=float) for g in groups]
        cleaned = [g for g in cleaned if len(g) >= 2]

        if len(cleaned) < 2:
            return {"error": "Need at least 2 groups with 2+ values each"}

        f_stat, p_value = scipy_stats.f_oneway(*cleaned)

        group_means = [float(np.mean(g)) for g in cleaned]
        group_sizes = [len(g) for g in cleaned]

        return {
            "test": "One-way ANOVA",
            "f_statistic": float(f_stat),
            "p_value": float(p_value),
            "significant": bool(p_value < 0.05),
            "group_count": len(cleaned),
            "group_means": group_means,
            "group_sizes": group_sizes,
            "interpretation": (
                "Significant difference between groups (p < 0.05)"
                if p_value < 0.05
                else "No significant difference between groups (p >= 0.05)"
            ),
        }

    def linear_regression(
        self, x_values: list[float], y_values: list[float]
    ) -> dict[str, Any]:
        """Simple linear regression with R²."""
        pairs = [
            (a, b) for a, b in zip(x_values, y_values)
            if a is not None and b is not None
        ]
        if len(pairs) < 3:
            return {"error": "Need at least 3 paired values"}

        x = np.array([p[0] for p in pairs], dtype=float)
        y = np.array([p[1] for p in pairs], dtype=float)

        result = scipy_stats.linregress(x, y)

        return {
            "slope": float(result.slope),
            "intercept": float(result.intercept),
            "r_squared": float(result.rvalue ** 2),
            "r_value": float(result.rvalue),
            "p_value": float(result.pvalue),
            "std_error": float(result.stderr),
            "n": len(pairs),
            "interpretation": (
                f"{'Strong' if abs(result.rvalue) > 0.7 else 'Moderate' if abs(result.rvalue) > 0.4 else 'Weak'} "
                f"{'positive' if result.slope > 0 else 'negative'} relationship "
                f"(R²={result.rvalue**2:.3f}, p={'<0.001' if result.pvalue < 0.001 else f'{result.pvalue:.4f}'})"
            ),
        }

    def isolation_forest(
        self, data: list[list[float]], contamination: float = 0.1
    ) -> dict[str, Any]:
        """Multivariate anomaly detection using Isolation Forest."""
        from sklearn.ensemble import IsolationForest as IFModel

        arr = np.array(data, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)

        if len(arr) < 10:
            return {"error": "Need at least 10 samples for Isolation Forest"}

        model = IFModel(contamination=contamination, random_state=42, n_estimators=100)
        predictions = model.fit_predict(arr)
        scores = model.score_samples(arr)

        anomaly_mask = predictions == -1
        anomaly_indices = [int(i) for i in np.where(anomaly_mask)[0]]

        return {
            "method": "Isolation Forest",
            "contamination": contamination,
            "total_samples": len(arr),
            "anomaly_count": int(anomaly_mask.sum()),
            "anomaly_percentage": round(float(anomaly_mask.sum()) / len(arr) * 100, 2),
            "anomaly_indices": anomaly_indices[:50],
            "anomaly_scores": [float(s) for s in scores[anomaly_mask][:20]],
        }

    def kmeans_clustering(
        self, data: list[list[float]], n_clusters: int = 3
    ) -> dict[str, Any]:
        """K-means clustering with silhouette score."""
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import StandardScaler

        arr = np.array(data, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)

        if len(arr) < n_clusters + 1:
            return {"error": f"Need at least {n_clusters + 1} samples for {n_clusters} clusters"}

        scaler = StandardScaler()
        scaled = scaler.fit_transform(arr)

        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)

        sil_score = float(silhouette_score(scaled, labels)) if n_clusters > 1 and len(set(labels)) > 1 else 0.0

        cluster_sizes = [int((labels == i).sum()) for i in range(n_clusters)]
        centroids = scaler.inverse_transform(model.cluster_centers_).tolist()

        return {
            "method": "K-Means",
            "n_clusters": n_clusters,
            "labels": [int(l) for l in labels],
            "cluster_sizes": cluster_sizes,
            "silhouette_score": round(sil_score, 4),
            "centroids": centroids,
            "inertia": float(model.inertia_),
            "interpretation": (
                f"{'Good' if sil_score > 0.5 else 'Moderate' if sil_score > 0.25 else 'Weak'} "
                f"cluster separation (silhouette={sil_score:.3f}) across {n_clusters} clusters"
            ),
        }

    def dbscan_clustering(
        self, data: list[list[float]], eps: float = 0.5, min_samples: int = 5
    ) -> dict[str, Any]:
        """DBSCAN density-based clustering."""
        from sklearn.cluster import DBSCAN
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import StandardScaler

        arr = np.array(data, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)

        if len(arr) < min_samples:
            return {"error": f"Need at least {min_samples} samples"}

        scaler = StandardScaler()
        scaled = scaler.fit_transform(arr)

        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(scaled)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        noise_count = int((labels == -1).sum())

        sil_score = None
        if n_clusters > 1 and len(set(labels)) > 1:
            non_noise = labels != -1
            if non_noise.sum() >= 2:
                sil_score = float(silhouette_score(scaled[non_noise], labels[non_noise]))

        cluster_sizes = [int((labels == i).sum()) for i in range(n_clusters)]

        return {
            "method": "DBSCAN",
            "n_clusters": n_clusters,
            "labels": [int(l) for l in labels],
            "cluster_sizes": cluster_sizes,
            "noise_count": noise_count,
            "silhouette_score": round(sil_score, 4) if sil_score is not None else None,
            "eps": eps,
            "min_samples": min_samples,
        }

    def change_point_detection(
        self, values: list[float], threshold: float = 1.0
    ) -> dict[str, Any]:
        """CUSUM-based change point detection."""
        arr = np.array([v for v in values if v is not None], dtype=float)
        if len(arr) < 10:
            return {"error": "Need at least 10 values for change point detection"}

        mean = np.mean(arr)
        std = np.std(arr, ddof=1)
        if std == 0:
            return {"change_points": [], "n_changes": 0, "note": "Zero variance — no changes possible"}

        normalized = (arr - mean) / std

        # CUSUM algorithm
        s_pos = np.zeros(len(normalized))
        s_neg = np.zeros(len(normalized))
        change_points = []

        for i in range(1, len(normalized)):
            s_pos[i] = max(0, s_pos[i - 1] + normalized[i] - 0.5)
            s_neg[i] = min(0, s_neg[i - 1] + normalized[i] + 0.5)

            if s_pos[i] > threshold or s_neg[i] < -threshold:
                change_points.append(int(i))
                s_pos[i] = 0
                s_neg[i] = 0

        return {
            "method": "CUSUM",
            "change_points": change_points,
            "n_changes": len(change_points),
            "threshold": threshold,
            "series_length": len(arr),
            "mean": float(mean),
            "std": float(std),
        }

    def trend_analysis(
        self,
        values: list[float],
        timestamps: list[float] | None = None,
        window: int = 5,
    ) -> dict[str, Any]:
        """Trend analysis with linear fit and rolling statistics."""
        arr = np.array([v for v in values if v is not None], dtype=float)
        if len(arr) < 5:
            return {"error": "Need at least 5 values for trend analysis"}

        x = np.array(timestamps[:len(arr)], dtype=float) if timestamps else np.arange(len(arr), dtype=float)

        # Linear trend
        result = scipy_stats.linregress(x, arr)
        r_squared = float(result.rvalue ** 2)

        # Direction
        if abs(result.slope) < 1e-10:
            direction = "stable"
        elif result.slope > 0:
            direction = "increasing"
        else:
            direction = "decreasing"

        # Rolling mean for smoothing
        if len(arr) >= window:
            rolling_mean = np.convolve(arr, np.ones(window) / window, mode="valid").tolist()
        else:
            rolling_mean = arr.tolist()

        # Simple seasonality check via autocorrelation
        seasonality_detected = False
        if len(arr) >= 20:
            residuals = arr - (result.slope * x + result.intercept)
            autocorr = np.correlate(residuals, residuals, mode="full")
            autocorr = autocorr[len(autocorr) // 2:]
            autocorr = autocorr / autocorr[0] if autocorr[0] != 0 else autocorr
            # Look for peaks beyond lag 1
            for lag in range(2, min(len(autocorr), len(arr) // 2)):
                if autocorr[lag] > 0.5:
                    seasonality_detected = True
                    break

        # Change points within the trend
        cp = self.change_point_detection(values)
        change_points = cp.get("change_points", []) if "error" not in cp else []

        return {
            "direction": direction,
            "slope": float(result.slope),
            "intercept": float(result.intercept),
            "r_squared": r_squared,
            "p_value": float(result.pvalue),
            "rolling_mean": [round(v, 4) for v in rolling_mean],
            "change_points": change_points,
            "seasonality_detected": seasonality_detected,
            "series_length": len(arr),
            "interpretation": (
                f"{'Strong' if r_squared > 0.7 else 'Moderate' if r_squared > 0.3 else 'Weak'} "
                f"{direction} trend (R²={r_squared:.3f})"
                f"{', seasonality detected' if seasonality_detected else ''}"
                f"{f', {len(change_points)} change points' if change_points else ''}"
            ),
        }

    # === Predictive Analytics (Phase 3) ===

    def forecast(
        self,
        values: list[float],
        periods: int = 5,
        method: str = "arima",
    ) -> dict[str, Any]:
        """Time series forecasting."""
        arr = np.array([v for v in values if v is not None], dtype=float)
        if len(arr) < 10:
            return {"error": "Need at least 10 values for forecasting"}

        if method == "arima":
            try:
                from statsmodels.tsa.arima.model import ARIMA

                model = ARIMA(arr, order=(1, 1, 1))
                fitted = model.fit()
                forecast_result = fitted.get_forecast(steps=periods)
                predicted = forecast_result.predicted_mean.tolist()
                conf_int = forecast_result.conf_int()

                confidence_intervals = []
                for i in range(len(predicted)):
                    if hasattr(conf_int, 'iloc'):
                        lower, upper = float(conf_int.iloc[i, 0]), float(conf_int.iloc[i, 1])
                    else:
                        lower, upper = float(conf_int[i, 0]), float(conf_int[i, 1])
                    confidence_intervals.append({"lower": lower, "upper": upper})

                return {
                    "method": "ARIMA(1,1,1)",
                    "predicted_values": [round(v, 4) for v in predicted],
                    "confidence_intervals": confidence_intervals,
                    "periods": periods,
                    "aic": float(fitted.aic),
                    "interpretation": (
                        f"Forecast {periods} periods ahead using ARIMA. "
                        f"AIC={fitted.aic:.1f}"
                    ),
                }
            except Exception as e:
                return {"error": f"ARIMA forecast failed: {e}", "method": "arima"}

        elif method == "linear":
            x = np.arange(len(arr))
            result = scipy_stats.linregress(x, arr)
            future_x = np.arange(len(arr), len(arr) + periods)
            predicted = (result.slope * future_x + result.intercept).tolist()

            # Simple confidence interval based on std error
            std_err = float(result.stderr) * np.sqrt(1 + 1 / len(arr))
            confidence_intervals = [
                {"lower": v - 1.96 * std_err * (i + 1), "upper": v + 1.96 * std_err * (i + 1)}
                for i, v in enumerate(predicted)
            ]

            return {
                "method": "Linear Extrapolation",
                "predicted_values": [round(v, 4) for v in predicted],
                "confidence_intervals": confidence_intervals,
                "periods": periods,
                "r_squared": float(result.rvalue ** 2),
            }

        return {"error": f"Unknown forecast method: {method}"}

    def classification_predict(
        self,
        features: list[list[float]],
        labels: list[Any],
        new_data: list[list[float]],
    ) -> dict[str, Any]:
        """Classification prediction using Random Forest."""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score
        from sklearn.preprocessing import StandardScaler

        X = np.array(features, dtype=float)
        y = np.array(labels)

        if len(X) < 10:
            return {"error": "Need at least 10 training samples"}
        if len(set(y)) < 2:
            return {"error": "Need at least 2 classes"}

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = RandomForestClassifier(n_estimators=100, random_state=42)

        # Cross-validate
        n_splits = min(5, len(X))
        if n_splits >= 2:
            cv_scores = cross_val_score(model, X_scaled, y, cv=n_splits)
            accuracy = float(cv_scores.mean())
        else:
            accuracy = 0.0

        # Fit on all data
        model.fit(X_scaled, y)

        # Predict new data
        new_X = np.array(new_data, dtype=float)
        new_X_scaled = scaler.transform(new_X)
        predictions = model.predict(new_X_scaled).tolist()
        probabilities = model.predict_proba(new_X_scaled).tolist()

        feature_importance = model.feature_importances_.tolist()

        return {
            "method": "Random Forest Classifier",
            "predictions": predictions,
            "probabilities": probabilities,
            "cross_val_accuracy": round(accuracy, 4),
            "feature_importance": [round(f, 4) for f in feature_importance],
            "classes": model.classes_.tolist(),
            "n_training_samples": len(X),
        }

    def what_if(
        self,
        x_values: list[float],
        y_values: list[float],
        scenarios: list[float],
    ) -> dict[str, Any]:
        """What-if scenario analysis on a fitted linear model."""
        pairs = [
            (a, b) for a, b in zip(x_values, y_values)
            if a is not None and b is not None
        ]
        if len(pairs) < 3:
            return {"error": "Need at least 3 paired values for what-if analysis"}

        x = np.array([p[0] for p in pairs], dtype=float)
        y = np.array([p[1] for p in pairs], dtype=float)

        result = scipy_stats.linregress(x, y)

        predictions = []
        for scenario_val in scenarios:
            predicted = result.slope * scenario_val + result.intercept
            # Prediction interval
            se = float(result.stderr) * np.sqrt(
                1 + 1 / len(x) + (scenario_val - np.mean(x)) ** 2 / np.sum((x - np.mean(x)) ** 2)
            )
            predictions.append({
                "input": scenario_val,
                "predicted": round(float(predicted), 4),
                "lower_95": round(float(predicted - 1.96 * se), 4),
                "upper_95": round(float(predicted + 1.96 * se), 4),
            })

        return {
            "method": "Linear What-If",
            "model_r_squared": round(float(result.rvalue ** 2), 4),
            "model_slope": round(float(result.slope), 4),
            "model_intercept": round(float(result.intercept), 4),
            "scenarios": predictions,
        }


stats_engine = StatsEngine()
