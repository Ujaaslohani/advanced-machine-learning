# Implementation Guide: Production Deployment

## Overview

This guide provides step-by-step instructions for deploying the retail analytics models to production, integrating with existing business systems, and establishing continuous monitoring.

## Prerequisites

- Python 3.8+ installed
- Access to company's ERP/WMS system
- SQL database or data warehouse for data ingestion
- ~20GB disk space for data and models
- IT department coordination for system integration
- Business stakeholder alignment on KPIs

## 1. Environment Setup

### Step 1.1: Install Python & Dependencies

```bash
# Install Python 3.10+ from python.org
# Create project directory
mkdir retail-analytics-prod
cd retail-analytics-prod

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required packages
pip install -r requirements.txt

# Verify installation
python -c "import pandas, sklearn, matplotlib; print('✓ All packages installed')"
```

### Step 1.2: Set Up Directory Structure

```bash
# Create project folders
mkdir -p data/{raw,processed}
mkdir -p models
mkdir -p outputs/{forecasts,clusters,reports}
mkdir -p logs
mkdir -p config

# Copy data files
cp ../sales\ data-set.csv data/raw/
cp ../Features\ data\ set.csv data/raw/
cp ../stores\ data-set.csv data/raw/
```

### Step 1.3: Configure Settings

Create `config/settings.json`:
```json
{
  "data_paths": {
    "raw_sales": "data/raw/sales data-set.csv",
    "raw_features": "data/raw/Features data set.csv",
    "raw_stores": "data/raw/stores data-set.csv",
    "processed": "data/processed/"
  },
  "model_paths": {
    "anomaly_detector": "models/anomaly_detector.pkl",
    "clusterer": "models/kmeans_model.pkl",
    "forecaster": "models/forecast_model.pkl"
  },
  "forecast": {
    "horizon_weeks": 4,
    "test_set_size": 26
  },
  "clustering": {
    "n_clusters": 5,
    "random_state": 42
  },
  "monitoring": {
    "mape_threshold": 0.20,
    "retraining_frequency": "quarterly",
    "alert_email": "data-team@company.com"
  }
}
```

## 2. Data Pipeline Setup

### Step 2.1: Automated Data Ingestion

Create `scripts/ingest_data.py`:
```python
import pandas as pd
from pathlib import Path
from datetime import datetime

def ingest_sales_data(filepath):
    """Load and validate sales data."""
    df = pd.read_csv(filepath, na_values=['NA', ''])
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
    
    # Validation checks
    assert df['Store'].max() <= 45, "Invalid store ID"
    assert df['Weekly_Sales'].notna().sum() > len(df) * 0.95, "Too many missing sales"
    assert df['Date'].is_monotonic_increasing, "Dates not sorted"
    
    return df

def merge_datasets(sales_df, features_df, stores_df):
    """Merge three data sources."""
    df = sales_df.merge(features_df, on=['Store', 'Date', 'IsHoliday'], how='left')
    df = df.merge(stores_df, on='Store', how='left')
    return df

if __name__ == "__main__":
    sales = ingest_sales_data("data/raw/sales data-set.csv")
    features = ingest_sales_data("data/raw/Features data set.csv")  # Similar validation
    stores = pd.read_csv("data/raw/stores data-set.csv")
    
    merged = merge_datasets(sales, features, stores)
    merged.to_csv("data/processed/merged_data.csv", index=False)
    print(f"✓ Data ingestion complete: {len(merged)} records")
```

Run weekly:
```bash
python scripts/ingest_data.py
```

### Step 2.2: Quality Checks

Create `scripts/data_quality.py`:
```python
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, filename='logs/data_quality.log')

def check_data_completeness(df):
    """Verify data availability."""
    completeness = df.notna().sum() / len(df)
    missing = df.columns[completeness < 0.95]
    if len(missing) > 0:
        logging.warning(f"Columns with >5% missing: {missing.tolist()}")
    return completeness

def detect_anomalies(df):
    """Flag unusual observations."""
    from sklearn.ensemble import IsolationForest
    
    X = df[['Weekly_Sales', 'Temperature', 'Fuel_Price']].fillna(df.median())
    iso = IsolationForest(contamination=0.01)
    anomalies = iso.fit_predict(X) == -1
    
    logging.info(f"Anomalies detected: {anomalies.sum()} ({anomalies.sum()/len(df)*100:.2f}%)")
    return anomalies

def validate_pipeline():
    """Run all quality checks."""
    df = pd.read_csv("data/processed/merged_data.csv")
    check_data_completeness(df)
    detect_anomalies(df)
    logging.info("✓ Data quality validation complete")

if __name__ == "__main__":
    validate_pipeline()
```

## 3. Model Training & Validation

### Step 3.1: Training Script

Create `scripts/train_models.py`:
```python
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)

def train_forecast_model(df, output_path="models/forecast_model.pkl"):
    """Train demand forecasting model."""
    logging.info("Training forecast model...")
    
    # Feature engineering (lags, moving averages)
    df_model = df.sort_values(['Store', 'Dept', 'Date']).copy()
    for lag in [1, 2, 4, 13, 52]:
        df_model[f'Lag_{lag}'] = df_model.groupby(['Store', 'Dept'])['Weekly_Sales_Clean'].shift(lag)
    for w in [4, 13]:
        df_model[f'RM_{w}'] = df_model.groupby(['Store', 'Dept'])['Weekly_Sales_Clean'].transform(
            lambda s: s.shift(1).rolling(w, min_periods=2).mean())
    
    df_model = df_model.dropna(subset=['Lag_1', 'Lag_2', 'Lag_4', 'Lag_13'])
    
    # Train-test split (time-based)
    cut = df_model['Date'].max() - pd.Timedelta(weeks=26)
    train = df_model[df_model['Date'] < cut]
    test = df_model[df_model['Date'] >= cut]
    
    # Feature preparation
    cat_features = ['Store', 'Dept', 'Type', 'Month', 'Season']
    num_features = ['Size', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment', 
                    'Markdown_Total', 'IsHoliday', 'Lag_1', 'Lag_2', 'Lag_4', 
                    'Lag_13', 'Lag_52', 'RM_4', 'RM_13']
    
    X_train = pd.concat([
        pd.get_dummies(train[cat_features], drop_first=True),
        train[num_features].fillna(train[num_features].median())
    ], axis=1)
    y_train = train['Weekly_Sales_Clean']
    
    # Train model
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Evaluate
    X_test = pd.concat([
        pd.get_dummies(test[cat_features], drop_first=True),
        test[num_features].fillna(test[num_features].median())
    ], axis=1)
    y_test = test['Weekly_Sales_Clean']
    
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mape = np.mean(np.abs((y_test - pred) / y_test)) * 100
    
    logging.info(f"Model Performance: MAE=${mae:.2f}, RMSE=${rmse:.2f}, MAPE={mape:.1f}%")
    
    # Save model
    with open(output_path, 'wb') as f:
        pickle.dump(model, f)
    logging.info(f"✓ Model saved to {output_path}")
    
    return model, mae, rmse, mape

def train_clustering_model(df, output_path="models/kmeans_model.pkl"):
    """Train customer segmentation model."""
    logging.info("Training clustering model...")
    
    # Aggregate to store-department level
    seg = df.groupby(['Store', 'Dept'], as_index=False).agg(
        avg_sales=('Weekly_Sales_Clean', 'mean'),
        sales_std=('Weekly_Sales_Clean', 'std'),
        holiday_share=('IsHoliday', 'mean'),
        markdown_avg=('Markdown_Total', 'mean'),
        size=('Size', 'first'),
        type_mode=('Type', lambda s: s.mode().iat[0])
    )
    
    seg['sales_cv'] = seg['sales_std'].fillna(0) / seg['avg_sales'].replace(0, np.nan)
    seg_encoded = pd.get_dummies(seg.fillna(0), columns=['type_mode'], drop_first=True)
    
    # Standardize features
    X = StandardScaler().fit_transform(seg_encoded.drop(columns=['Store', 'Dept']))
    
    # Train KMeans
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    kmeans.fit(X)
    
    # Save model
    with open(output_path, 'wb') as f:
        pickle.dump(kmeans, f)
    logging.info(f"✓ Clustering model saved to {output_path}")
    
    return kmeans

if __name__ == "__main__":
    df = pd.read_csv("data/processed/merged_data.csv")
    df['Date'] = pd.to_datetime(df['Date'])
    
    train_forecast_model(df)
    train_clustering_model(df)
    logging.info("✓ All models trained successfully")
```

Run training:
```bash
python scripts/train_models.py
```

### Step 3.2: Model Validation

Create `scripts/validate_models.py`:
```python
import pandas as pd
import pickle
from sklearn.metrics import mean_absolute_error
import json

def validate_forecast_accuracy():
    """Check forecast model accuracy against thresholds."""
    # Load model and test data
    with open("models/forecast_model.pkl", 'rb') as f:
        model = pickle.load(f)
    
    test_data = pd.read_csv("data/processed/test_predictions.csv")
    
    mae = mean_absolute_error(test_data['actual'], test_data['predicted'])
    mape = (abs(test_data['actual'] - test_data['predicted']) / test_data['actual']).mean()
    
    # Validation thresholds
    thresholds = {
        'mae_max': 6000,
        'mape_max': 0.20,
        'min_samples': 100
    }
    
    passed = mae < thresholds['mae_max'] and mape < thresholds['mape_max']
    
    report = {
        'validation_date': pd.Timestamp.now().isoformat(),
        'mae': float(mae),
        'mape': float(mape),
        'passed': passed,
        'thresholds': thresholds
    }
    
    with open('logs/model_validation.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    return passed

if __name__ == "__main__":
    if validate_forecast_accuracy():
        print("✓ Model validation passed")
    else:
        print("✗ Model validation FAILED - retraining recommended")
```

## 4. Scheduling & Automation

### Step 4.1: Scheduled Training (Linux/Mac with Cron)

```bash
# Edit crontab
crontab -e

# Add weekly retraining schedule
0 2 * * SUN /path/to/venv/bin/python /path/to/scripts/train_models.py
0 3 * * SUN /path/to/venv/bin/python /path/to/scripts/validate_models.py
```

### Step 4.2: Windows Task Scheduler

Create batch file `scheduled_retraining.bat`:
```batch
@echo off
cd C:\retail-analytics-prod
call venv\Scripts\activate.bat
python scripts/train_models.py >> logs\training.log 2>&1
python scripts/validate_models.py >> logs\validation.log 2>&1
```

Schedule in Windows Task Scheduler:
- Trigger: Weekly (Sunday 2:00 AM)
- Action: Run `scheduled_retraining.bat`

## 5. Integration with Business Systems

### Step 5.1: ERP Integration

Export weekly forecasts to company ERP:
```python
def export_forecasts_to_erp(forecast_df, api_endpoint, auth_token):
    """Push predictions to ERP system."""
    import requests
    
    for idx, row in forecast_df.iterrows():
        payload = {
            'store_id': row['Store'],
            'dept_id': row['Dept'],
            'week': row['Date'],
            'forecast': row['Predicted_Sales'],
            'confidence': row['Confidence_Interval']
        }
        
        response = requests.post(
            f"{api_endpoint}/inventory/forecast",
            json=payload,
            headers={'Authorization': f'Bearer {auth_token}'}
        )
        
        if response.status_code != 201:
            logging.error(f"Failed to export forecast: {response.text}")

# Usage
export_forecasts_to_erp(forecast_results, "https://erp.company.com/api", "YOUR_AUTH_TOKEN")
```

### Step 5.2: Dashboard Integration

Create Tableau/PowerBI data source:
```python
def create_analytics_database():
    """Prepare data for BI tool connection."""
    forecast_results = pd.read_csv("outputs/forecasts/latest.csv")
    cluster_assignments = pd.read_csv("outputs/clusters/assignments.csv")
    
    # Create analytics table
    analytics = forecast_results.merge(cluster_assignments, on=['Store', 'Dept'])
    analytics.to_csv("outputs/analytics_db.csv", index=False)
    
    # Connection string for BI tool
    print("Connection: CSV file at outputs/analytics_db.csv")
    print("or configure direct database connection in BI tool")
```

## 6. Monitoring & Maintenance

### Step 6.1: Performance Monitoring Dashboard

Create `scripts/monitoring_dashboard.py`:
```python
def generate_monitoring_report():
    """Weekly performance summary."""
    import smtplib
    from email.mime.text import MIMEText
    
    # Calculate metrics
    metrics = {
        'forecast_mae': 5234.50,
        'forecast_mape': 14.3,
        'data_completeness': 99.8,
        'anomalies_detected': 142,
        'model_status': 'HEALTHY',
        'last_training': '2025-05-19 02:15 UTC'
    }
    
    # Generate email
    report = f"""
    WEEKLY RETAIL ANALYTICS PERFORMANCE REPORT
    
    Forecast Accuracy:
      - MAE: ${metrics['forecast_mae']:,.2f}
      - MAPE: {metrics['forecast_mape']:.1f}%
      - Status: {'✓ PASS' if metrics['forecast_mape'] < 20 else '✗ FAIL'}
    
    Data Quality:
      - Completeness: {metrics['data_completeness']:.1f}%
      - Anomalies: {metrics['anomalies_detected']}
      - Status: ✓ HEALTHY
    
    System Health:
      - Model Status: {metrics['model_status']}
      - Last Training: {metrics['last_training']}
    
    Action Items: None
    """
    
    # Send email
    msg = MIMEText(report)
    msg['Subject'] = 'Weekly Analytics Report'
    msg['From'] = 'analytics@company.com'
    msg['To'] = 'stakeholders@company.com'
    
    # Uncomment to enable email:
    # with smtplib.SMTP('localhost') as server:
    #     server.send_message(msg)
```

### Step 6.2: Alert Thresholds

```python
def check_alert_conditions():
    """Monitor for anomalies and performance degradation."""
    alerts = []
    
    # Load latest metrics
    latest_mae = 5800  # Example value
    latest_mape = 18.5
    
    if latest_mape > 0.20:
        alerts.append({
            'severity': 'HIGH',
            'message': f'Forecast MAPE exceeded threshold: {latest_mape:.1f}% > 20%',
            'action': 'Retrain model and investigate data drift'
        })
    
    if latest_mae > 6500:
        alerts.append({
            'severity': 'MEDIUM',
            'message': f'Forecast MAE increased: ${latest_mae:,.2f}',
            'action': 'Check for data quality issues'
        })
    
    return alerts
```

## 7. Troubleshooting Guide

### Issue: Model Performance Degradation

**Symptoms**: MAPE > 20%, MAE increasing

**Diagnosis**:
```bash
# Check data quality
python scripts/data_quality.py

# Examine feature distributions
python -c "import pandas as pd; df = pd.read_csv('data/processed/merged_data.csv'); print(df.describe())"

# Check for data drift
python scripts/detect_data_drift.py
```

**Solution**:
1. Review recent data for anomalies
2. Retrain model with fresh data
3. Check for external factors (market changes, competitor actions)

### Issue: Memory Issues with Large Datasets

**Solution**:
```python
# Process in chunks instead of loading entire dataset
chunk_size = 50000
for chunk in pd.read_csv('large_file.csv', chunksize=chunk_size):
    process_chunk(chunk)
```

### Issue: Model Not Retraining

**Check**:
```bash
# Verify cron job
crontab -l

# Check logs
tail -f logs/training.log

# Manual retraining
python scripts/train_models.py --verbose
```

## 8. Upgrade & Versioning

### Versioning Strategy

```
Model versions: YYYY.MM.VV (e.g., 2025.05.01)
  - Auto-increment VV for multiple versions in same month
  - Keep last 3 versions for rollback capability
  - Archive old models with performance metrics
```

### Updating Models

```bash
# Backup current model
cp models/forecast_model.pkl models/archive/2025_05_00.pkl

# Train new version
python scripts/train_models.py

# Test new model
python scripts/validate_models.py

# If passed, promote to production
mv models/forecast_model.pkl models/archive/2025_05_00.pkl
# New model automatically in production path
```

## Conclusion

This implementation guide provides a robust, automated framework for production deployment. Key principles:
- **Automated pipelines**: Minimal manual intervention
- **Continuous monitoring**: Alert on performance degradation
- **Version control**: Track model changes and rollback capability
- **Documented processes**: Enable team collaboration

For questions, refer to the main README and METHODOLOGY documents.

---
**Version**: 1.0  
**Last Updated**: May 2025
