"""
Preprocessing utilities for Retail Analytics project
Handles data loading, cleaning, and feature engineering
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple


def load_raw_data(base_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load the three source datasets.
    
    Returns:
        Tuple of (sales_df, features_df, stores_df)
    """
    base = Path(base_path)
    
    sales = pd.read_csv(base / 'sales data-set.csv', na_values=['NA', ''])
    features = pd.read_csv(base / 'Features data set.csv', na_values=['NA', ''])
    stores = pd.read_csv(base / 'stores data-set.csv', na_values=['NA', ''])
    
    # Convert dates
    for df in [sales, features]:
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
    
    # Convert IsHoliday to boolean
    for df in [sales, features]:
        df['IsHoliday'] = df['IsHoliday'].astype(str).str.upper().eq('TRUE')
    
    return sales, features, stores


def merge_datasets(sales: pd.DataFrame, features: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """
    Merge three datasets into a single analysis table.
    """
    df = sales.merge(features, on=['Store', 'Date', 'IsHoliday'], how='left')
    df = df.merge(stores, on='Store', how='left')
    return df


def handle_markdowns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean markdown columns and create aggregate markdown variable.
    
    Missing values treated as 0 (no promotion).
    """
    md_cols = [c for c in df.columns if c.startswith('MarkDown')]
    df[md_cols] = df[md_cols].fillna(0)
    df['Markdown_Total'] = df[md_cols].sum(axis=1)
    return df


def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract temporal features from Date column.
    """
    df['Month'] = df['Date'].dt.month
    df['Week'] = df['Date'].dt.isocalendar().week
    df['Quarter'] = df['Date'].dt.quarter
    df['Year'] = df['Date'].dt.year
    
    # Map months to seasons
    season_map = {
        12: 'Winter', 1: 'Winter', 2: 'Winter',
        3: 'Spring', 4: 'Spring', 5: 'Spring',
        6: 'Summer', 7: 'Summer', 8: 'Summer',
        9: 'Fall', 10: 'Fall', 11: 'Fall'
    }
    df['Season'] = df['Month'].map(season_map)
    
    return df


def preprocess_pipeline(base_path: str) -> pd.DataFrame:
    """
    Complete preprocessing pipeline.
    Loads data, merges, cleans, and creates features.
    """
    # Load
    sales, features, stores = load_raw_data(base_path)
    
    # Merge
    df = merge_datasets(sales, features, stores)
    
    # Clean markdowns
    df = handle_markdowns(df)
    
    # Create features
    df = create_temporal_features(df)
    
    # Sort for time-series operations
    df = df.sort_values(['Store', 'Dept', 'Date']).reset_index(drop=True)
    
    return df


if __name__ == '__main__':
    # Example usage
    df = preprocess_pipeline('.')
    print(f"Data shape: {df.shape}")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"Stores: {df['Store'].nunique()}, Departments: {df['Dept'].nunique()}")
    print(df.head())
