"""
Clustering and segmentation utilities for Retail Analytics project
Store-department segmentation and cluster analysis
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from typing import Tuple, Dict


def prepare_segmentation_data(df: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Aggregate sales data to store-department level and prepare features.
    
    Returns:
        Tuple of (scaled_features, store_dept_summary)
    """
    # Aggregate to Store-Dept level
    seg = df.groupby(['Store', 'Dept'], as_index=False).agg(
        avg_sales=('Weekly_Sales_Clean', 'mean'),
        sales_std=('Weekly_Sales_Clean', 'std'),
        holiday_share=('IsHoliday', 'mean'),
        markdown_avg=('Markdown_Total', 'mean'),
        size=('Size', 'first'),
        type_mode=('Type', lambda s: s.mode().iat[0] if len(s.mode()) > 0 else s.iloc[0])
    )
    
    # Create coefficient of variation
    seg['sales_cv'] = seg['sales_std'].fillna(0) / seg['avg_sales'].replace(0, np.nan)
    
    # One-hot encode store type
    seg = pd.get_dummies(seg.fillna(0), columns=['type_mode'], drop_first=True)
    
    # Extract features and standardize
    feature_cols = [c for c in seg.columns if c not in ['Store', 'Dept']]
    X = StandardScaler().fit_transform(seg[feature_cols])
    
    return X, seg.drop(columns=[c for c in seg.columns if c.startswith('type_mode')])


def find_optimal_clusters(X: np.ndarray, k_range: range = range(2, 7)) -> Tuple[int, Dict]:
    """
    Find optimal number of clusters using silhouette score.
    
    Returns:
        Tuple of (best_k, metrics_dict)
    """
    metrics = {}
    silhouette_scores = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        
        sil_score = silhouette_score(X, labels)
        db_score = davies_bouldin_score(X, labels)
        ch_score = calinski_harabasz_score(X, labels)
        
        metrics[k] = {
            'silhouette': sil_score,
            'davies_bouldin': db_score,
            'calinski_harabasz': ch_score
        }
        silhouette_scores.append((k, sil_score))
    
    best_k = max(silhouette_scores, key=lambda x: x[1])[0]
    
    return best_k, metrics


def fit_clustering_model(X: np.ndarray, n_clusters: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit KMeans clustering model.
    
    Returns:
        Tuple of (cluster_labels, cluster_centers)
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    
    return labels, kmeans.cluster_centers_


def reduce_dimensions_for_visualization(X: np.ndarray, n_components: int = 2) -> np.ndarray:
    """
    Use PCA to reduce dimensions for 2D/3D visualization.
    """
    pca = PCA(n_components=n_components, random_state=42)
    X_reduced = pca.fit_transform(X)
    
    return X_reduced


def generate_cluster_profiles(seg: pd.DataFrame, cluster_labels: np.ndarray) -> pd.DataFrame:
    """
    Generate summary statistics for each cluster.
    """
    seg['Cluster'] = cluster_labels
    
    profiles = seg.groupby('Cluster').agg({
        'Store': 'count',
        'avg_sales': ['mean', 'std'],
        'sales_cv': 'mean',
        'holiday_share': 'mean',
        'markdown_avg': 'mean',
        'size': 'mean'
    }).round(2)
    
    profiles.columns = ['Store_Count', 'AvgSales_Mean', 'AvgSales_Std', 
                       'Volatility', 'HolidayShare', 'MarkdownAvg', 'StoreSize']
    
    return profiles


def segment_customers(df: pd.DataFrame, n_clusters: int = 5) -> Tuple[pd.DataFrame, Dict]:
    """
    Complete segmentation pipeline.
    """
    # Prepare data
    X, seg_summary = prepare_segmentation_data(df)
    
    # Fit model
    labels, centers = fit_clustering_model(X, n_clusters)
    
    # Add cluster assignments
    seg_summary['Cluster'] = labels
    
    # Generate profiles
    profiles = generate_cluster_profiles(seg_summary, labels)
    
    # Calculate quality metrics
    metrics = {
        'silhouette': silhouette_score(X, labels),
        'davies_bouldin': davies_bouldin_score(X, labels),
        'calinski_harabasz': calinski_harabasz_score(X, labels)
    }
    
    return seg_summary, metrics


if __name__ == '__main__':
    # Example usage
    from preprocessing import preprocess_pipeline
    from anomaly_detection import detect_anomalies
    
    df = preprocess_pipeline('.')
    df = detect_anomalies(df)
    
    seg, metrics = segment_customers(df, n_clusters=5)
    
    print(f"Silhouette Score: {metrics['silhouette']:.3f}")
    print(f"Davies-Bouldin Index: {metrics['davies_bouldin']:.3f}")
    print(f"Cluster distribution:\n{seg['Cluster'].value_counts().sort_index()}")
