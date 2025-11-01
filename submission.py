#  xero47/ Abhishek .
"""
Feature engineering for structural break detection in time series.

This module provides a class, `StructuralBreakFeatureKit`, for extracting
a comprehensive set of features from time series data that has been
partitioned into pre-break and post-break segments. These features are
designed to be used in machine learning models to classify whether a
significant structural break has occurred.
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings

# Suppress warnings from scipy.stats on small data slices, which is expected.
warnings.filterwarnings('ignore')

class StructuralBreakFeatureKit:
    """
    A feature engineering class to extract statistical and time-series-based
    features for detecting structural breaks.

    The primary method, `engineer_features`, processes a DataFrame of time series
    segments, comparing the "before" (period 0) and "after" (period 1)
    segments for each unique series ID.

    Attributes:
        feature_names_ (list): A list of generated feature names, populated after
                              `engineer_features` is called.
    """

    def __init__(self):
        self.feature_names_ = []

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generates features for each time series ID in the input DataFrame.

        Args:
            df (pd.DataFrame): A DataFrame with a MultiIndex ('id', 'time')
                               and columns ['value', 'period'], where period 0
                               represents the pre-break segment and period 1
                               represents the post-break segment.

        Returns:
            pd.DataFrame: A DataFrame where each row corresponds to a unique
                          series ID and columns are the engineered features.
        """
        # Pre-grouping by ID is a significant optimization over repeated `loc` calls.
        grouped_data = df.groupby(level='id')
        all_features = []

        for series_id, series_data in grouped_data:
            pre_break = series_data.query("period == 0")['value'].values
            post_break = series_data.query("period == 1")['value'].values
            full_series = series_data['value'].values

            # Delegate feature extraction for a single series to a helper method.
            features = self._extract_features_for_one_series(
                series_id, pre_break, post_break, full_series
            )
            all_features.append(features)

        # Convert the list of feature dictionaries into a DataFrame.
        features_df = pd.DataFrame(all_features).set_index('id')

        # Store the generated feature names.
        self.feature_names_ = features_df.columns.tolist()

        # Handle non-finite values before returning.
        features_df = self._clean_feature_dataframe(features_df)

        return features_df

    def _extract_features_for_one_series(self, series_id: str, pre: np.ndarray, post: np.ndarray, full: np.ndarray) -> dict:
        """Orchestrates feature calculation for a single time series."""
        features = {'id': series_id}

        # Pre-calculate common statistics to avoid redundant computations.
        pre_stats = self._get_basic_stats(pre)
        post_stats = self._get_basic_stats(post)
        full_stats = self._get_basic_stats(full)

        # Update the main feature dictionary with features from each category.
        features.update(self._calc_basic_stats_features(pre_stats, post_stats, full_stats))
        features.update(self._calc_distribution_features(pre, post))
        features.update(self._calc_time_series_features(pre, post, full, pre_stats, post_stats, full_stats))
        features.update(self._calc_variance_features(pre_stats, post_stats))
        features.update(self._calc_trend_features(pre, post))
        features.update(self._calc_quantile_features(pre, post))
        features.update(self._calc_stat_test_features(pre, post))
        features.update(self._calc_segment_features(pre, post))

        return features

    def _get_basic_stats(self, data: np.ndarray) -> dict:
        """Computes a dictionary of basic descriptive statistics for an array."""
        if len(data) < 3:  # Handle edge cases with insufficient data.
            return {
                'mean': 0, 'std': 0, 'var': 0, 'min': 0, 'max': 0,
                'skew': 0, 'kurt': 0, 'median': 0, 'q25': 0, 'q75': 0
            }
        return {
            'mean': np.mean(data), 'std': np.std(data), 'var': np.var(data),
            'min': np.min(data), 'max': np.max(data), 'skew': stats.skew(data),
            'kurt': stats.kurtosis(data), 'median': np.median(data),
            'q25': np.percentile(data, 25), 'q75': np.percentile(data, 75)
        }

    # --- Feature Calculation Methods ---

    def _calc_basic_stats_features(self, pre_stats: dict, post_stats: dict, full_stats: dict) -> dict:
        """Calculates features based on moments and basic descriptive stats."""
        epsilon = 1e-8  # To prevent division by zero.
        pre_range = pre_stats['max'] - pre_stats['min']
        post_range = post_stats['max'] - post_stats['min']

        return {
            'pre_mean': pre_stats['mean'], 'post_mean': post_stats['mean'],
            'mean_diff': post_stats['mean'] - pre_stats['mean'],
            'mean_ratio': post_stats['mean'] / (pre_stats['mean'] + epsilon),
            'pre_std': pre_stats['std'], 'post_std': post_stats['std'],
            'std_diff': post_stats['std'] - pre_stats['std'],
            'std_ratio': post_stats['std'] / (pre_stats['std'] + epsilon),
            'pre_skew': pre_stats['skew'], 'post_skew': post_stats['skew'],
            'skew_diff': post_stats['skew'] - pre_stats['skew'],
            'pre_kurt': pre_stats['kurt'], 'post_kurt': post_stats['kurt'],
            'kurt_diff': post_stats['kurt'] - pre_stats['kurt'],
            'pre_range': pre_range, 'post_range': post_range,
            'range_diff': post_range - pre_range
        }

    def _calc_distribution_features(self, pre: np.ndarray, post: np.ndarray) -> dict:
        """Compares the distributions of the pre- and post-break segments."""
        features = {}
        # Wrap in a try-except block to handle errors on invalid inputs.
        try:
            if len(pre) > 1 and len(post) > 1:
                # KS-test: Assesses if two samples are from the same distribution.
                ks_stat, ks_pval = stats.ks_2samp(pre, post)
                features['ks_statistic'] = ks_stat
                features['ks_pvalue'] = ks_pval
                # Wasserstein distance: Measures the distance between distributions.
                features['wasserstein_dist'] = stats.wasserstein_distance(pre, post)
            else:
                features['ks_statistic'], features['ks_pvalue'], features['wasserstein_dist'] = 0, 1, 0
        except Exception:
            features['ks_statistic'], features['ks_pvalue'], features['wasserstein_dist'] = 0, 1, 0
        return features

    def _calc_time_series_features(self, pre: np.ndarray, post: np.ndarray, full: np.ndarray, pre_stats: dict, post_stats: dict, full_stats: dict) -> dict:
        """Calculates features related to the temporal ordering of the data."""
        epsilon = 1e-8
        pre_diff = np.diff(pre) if len(pre) > 1 else np.array([0])
        post_diff = np.diff(post) if len(post) > 1 else np.array([0])

        return {
            'pre_diff_mean': np.mean(pre_diff), 'pre_diff_std': np.std(pre_diff),
            'post_diff_mean': np.mean(post_diff), 'post_diff_std': np.std(post_diff),
            'diff_mean_change': np.mean(post_diff) - np.mean(pre_diff),
            'diff_std_change': np.std(post_diff) - np.std(pre_diff),
            # Normalize level/variance shifts by the full series's standard deviation.
            'level_shift_norm': abs(post_stats['mean'] - pre_stats['mean']) / (full_stats['std'] + epsilon),
            'variance_shift_norm': abs(post_stats['var'] - pre_stats['var']) / (full_stats['var'] + epsilon)
        }

    def _calc_variance_features(self, pre_stats: dict, post_stats: dict) -> dict:
        """Calculates features specifically related to changes in variance."""
        epsilon = 1e-8
        pre_cv = pre_stats['std'] / (abs(pre_stats['mean']) + epsilon)
        post_cv = post_stats['std'] / (abs(post_stats['mean']) + epsilon)

        return {
            'pre_var': pre_stats['var'], 'post_var': post_stats['var'],
            'var_ratio': post_stats['var'] / (pre_stats['var'] + epsilon),
            'var_diff': post_stats['var'] - pre_stats['var'],
            # Coefficient of Variation (CV) measures relative variability.
            'pre_cv': pre_cv, 'post_cv': post_cv, 'cv_diff': post_cv - pre_cv
        }

    def _calc_trend_features(self, pre: np.ndarray, post: np.ndarray) -> dict:
        """Estimates and compares the linear trend of each segment."""
        features = {}
        # Use a simple first-degree polynomial fit to estimate the linear trend slope.
        if len(pre) > 1:
            features['pre_trend_slope'] = np.polyfit(np.arange(len(pre)), pre, 1)[0]
        else:
            features['pre_trend_slope'] = 0

        if len(post) > 1:
            features['post_trend_slope'] = np.polyfit(np.arange(len(post)), post, 1)[0]
        else:
            features['post_trend_slope'] = 0

        features['trend_slope_diff'] = features['post_trend_slope'] - features['pre_trend_slope']
        return features

    def _calc_quantile_features(self, pre: np.ndarray, post: np.ndarray) -> dict:
        """Compares various quantiles of the two segments."""
        if len(pre) == 0 or len(post) == 0:
            return {}
        features = {}
        epsilon = 1e-8
        quantiles = [10, 25, 50, 75, 90]
        
        pre_q = np.percentile(pre, quantiles)
        post_q = np.percentile(post, quantiles)

        for i, q in enumerate(quantiles):
            features[f'q{q}_diff'] = post_q[i] - pre_q[i]
            features[f'q{q}_ratio'] = post_q[i] / (pre_q[i] + epsilon)

        # Interquartile Range (IQR) is a robust measure of statistical dispersion.
        pre_iqr = pre_q[3] - pre_q[1]
        post_iqr = post_q[3] - post_q[1]
        features['iqr_diff'] = post_iqr - pre_iqr
        features['iqr_ratio'] = post_iqr / (pre_iqr + epsilon)
        return features

    def _calc_stat_test_features(self, pre: np.ndarray, post: np.ndarray) -> dict:
        """Performs statistical tests to compare segment properties."""
        features = {}
        try:
            if len(pre) > 2 and len(post) > 2:
                # Levene test is robust for testing equality of variances.
                levene_stat, levene_pval = stats.levene(pre, post)
                features['levene_stat'] = levene_stat
                features['levene_pval'] = levene_pval
            else:
                features['levene_stat'], features['levene_pval'] = 0, 1
        except Exception:
            features['levene_stat'], features['levene_pval'] = 0, 1
        return features

    def _calc_segment_features(self, pre: np.ndarray, post: np.ndarray) -> dict:
        """Calculates features based on the lengths of the segments."""
        pre_len, post_len = len(pre), len(post)
        total_len = pre_len + post_len
        epsilon = 1e-8
        return {
            'pre_length': pre_len, 'post_length': post_len,
            'length_ratio': post_len / (pre_len + epsilon),
            'total_length': total_len,
            'pre_fraction': pre_len / (total_len + epsilon)
        }

    def _clean_feature_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handles infinite and NaN values in the feature DataFrame to ensure
        compatibility with machine learning models.
        """
        df.replace([np.inf, -np.inf], 1e10, inplace=True)
        df.fillna(0, inplace=True)
        return df


# --- Example Usage and Model Training ---

def prepare_data_for_lgbm(train_df, train_y, test_df=None):
    """
    A wrapper function to run the feature engineering pipeline.

    Args:
        train_df (pd.DataFrame): Training time series data.
        train_y (pd.Series): Training labels.
        test_df (pd.DataFrame, optional): Test time series data.

    Returns:
        A tuple containing (X_train, y_train, X_test, feature_builder_instance).
    """
    feature_builder = StructuralBreakFeatureKit()
    
    print("--- Processing Training Data ---")
    X_train = feature_builder.engineer_features(train_df)
    y_train = train_y.reindex(X_train.index) 
    
    X_test = None
    if test_df is not None:
        print("\n--- Processing Test Data ---")
        X_test = feature_builder.engineer_features(test_df)
        
    print(f"\nFeature engineering complete. Generated {len(feature_builder.feature_names_)} features.")
    return X_train, y_train, X_test, feature_builder


def train_lgbm_model(X_train, y_train):
    """
    Trains a LightGBM classifier on the engineered features.

    Args:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training labels.

    Returns:
        A trained lightgbm.LGBMClassifier model.
    """
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split

    X_train_part, X_val_part, y_train_part, y_val_part = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    params = {
        'objective': 'binary', 'metric': 'auc', 'boosting_type': 'gbdt',
        'n_estimators': 2000, 'learning_rate': 0.01, 'num_leaves': 31,
        'max_depth': -1, 'seed': 42, 'n_jobs': -1, 'verbose': -1,
        'colsample_bytree': 0.7, 'subsample': 0.7, 'reg_alpha': 0.1, 'reg_lambda': 0.1,
    }

    model = lgb.LGBMClassifier(**params)
    
    print("Training LightGBM model with early stopping...")
    model.fit(X_train_part, y_train_part,
              eval_set=[(X_val_part, y_val_part)],
              eval_metric='auc',
              callbacks=[lgb.early_stopping(100, verbose=True)])
    
    return model

