"""
Anomaly detection utilities for Retail Analytics project
Includes robust Z-score and Isolation Forest methods
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from typing import Tuple


def compute_rolling_statistics(df: pd.DataFrame, window: int = 4) -> Tuple[pd.Series, pd.Series]:
    """
    Compute rolling median and MAD (Median Absolute Deviation) for robust anomaly detection.
    
    Args:
        df: DataFrame with 'Weekly_Sales' column grouped by Store-Dept
        window: Rolling window size
        
    Returns:
        Tuple of (rolling_median, rolling_mad)
    """
    keys = ['Store', 'Dept']
    
    rolling_median = df.groupby(keys)['Weekly_Sales'].transform(
        lambda s: s.rolling(window, min_periods=2).median()
    )
    
    rolling_mad = df.groupby(keys)['Weekly_Sales'].transform(
        lambda s: s.rolling(window, min_periods=2).apply(
            lambda x: np.median(np.abs(x - np.median(x))), raw=True
        )
    )
    
    return rolling_median, rolling_mad


def compute_robust_zscore(sales: pd.Series, median: pd.Series, mad: pd.Series) -> pd.Series:
    """
    Compute robust Z-score using median and MAD.
    
    Formula: Z = 0.6745 * (X - median) / MAD
    0.6745 is the constant to make MAD equivalent to std for normal distribution
    """
    robust_z = 0.6745 * (sales - median) / mad.replace(0, np.nan)
    return robust_z


def isolation_forest_anomalies(df: pd.DataFrame, contamination: float = 0.01) -> np.ndarray:
    """
    Detect anomalies using Isolation Forest.
    
    Args:
        df: DataFrame with feature columns
        contamination: Expected proportion of anomalies (0.01 = 1%)
        
    Returns:
        Array of -1 (anomaly) or 1 (normal)
    """
    # Select features for anomaly detection
    features = ['Weekly_Sales', 'Temperature', 'Fuel_Price', 'CPI', 
                'Unemployment', 'Markdown_Total', 'Size']
    
    X = df[features].copy()
    
    # Handle missing values
    X = X.fillna(X.median(numeric_only=True))
    
    # One-hot encode categorical variables
    if 'Type' in df.columns:
        X = pd.concat([X, pd.get_dummies(df['Type'], prefix='Type', drop_first=True)], axis=1)
    
    # Fit Isolation Forest
    iso = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
    predictions = iso.fit_predict(X)
    
    return predictions


def detect_anomalies(df: pd.DataFrame, robust_z_threshold: float = 3.5,
                     contamination: float = 0.01) -> pd.DataFrame:
    """
    Comprehensive anomaly detection using both methods.
    
    Args:
        df: Input DataFrame with sales data
        robust_z_threshold: Threshold for robust Z-score flagging
        contamination: Expected proportion of anomalies for Isolation Forest
        
    Returns:
        DataFrame with 'Anomaly' and 'Weekly_Sales_Clean' columns added
    """
    # Compute rolling statistics
    rolling_median, rolling_mad = compute_rolling_statistics(df)
    
    # Robust Z-score
    robust_z = compute_robust_zscore(df['Weekly_Sales'], rolling_median, rolling_mad)
    robust_anomalies = robust_z.abs() > robust_z_threshold
    
    # Isolation Forest
    iso_predictions = isolation_forest_anomalies(df, contamination)
    iso_anomalies = iso_predictions == -1
    
    # Combined flagging (either method)
    df['Anomaly'] = robust_anomalies | iso_anomalies
    
    # Create cleaned sales (replace anomalies with median)
    keys = ['Store', 'Dept']
    median_sales = df.groupby(keys)['Weekly_Sales'].transform('median')
    df['Weekly_Sales_Clean'] = np.where(df['Anomaly'], median_sales, df['Weekly_Sales'])
    
    return df


if __name__ == '__main__':
    # Example usage
    from preprocessing import preprocess_pipeline
    
    df = preprocess_pipeline('.')
    df = detect_anomalies(df)
    
    print(f"Anomalies detected: {df['Anomaly'].sum()} ({df['Anomaly'].sum()/len(df)*100:.2f}%)")
    print(f"Cleaned sales range: ${df['Weekly_Sales_Clean'].min():,.0f} to ${df['Weekly_Sales_Clean'].max():,.0f}")
    print(df[df['Anomaly']][['Store', 'Dept', 'Date', 'Weekly_Sales', 'Weekly_Sales_Clean']].head())
