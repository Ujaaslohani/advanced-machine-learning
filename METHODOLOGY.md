# Methodology & Technical Approach

## Project Overview

This project applies machine learning and statistical methods to retail sales data to enable:
- Real-time anomaly detection and data quality monitoring
- Demand forecasting for inventory optimization
- Customer segmentation for personalized strategies
- Market basket analysis for cross-selling opportunities

## 1. Data Integration & Preprocessing

### Data Sources
- **Sales Data**: ~422K weekly observations across 45 stores, 99 departments, 156 weeks
- **Features Data**: Economic indicators (Temperature, Fuel Price, CPI, Unemployment) and promotional events
- **Stores Data**: Store metadata (Type, Size) for contextualization

### Preprocessing Steps
1. **Date Conversion**: Convert date strings to datetime objects (Day/Month/Year format)
2. **Missing Values**: 
   - MarkDown columns: Fill with 0 (represents no promotion)
   - Economic features: Use forward/backward fill or median imputation
3. **Feature Engineering**:
   - Aggregate markdowns: `Markdown_Total = sum(MarkDown1-5)`
   - Temporal features: Extract `Month`, derive `Season` from month
   - Store context: Merge size and type information

### Data Quality Checks
- Validate date continuity (weekly intervals)
- Check for duplicate records
- Identify zero or negative sales (handle as special cases)

## 2. Anomaly Detection

### Rationale
Anomalies can distort learning algorithms and hide genuine insights. We use a two-pronged approach:
1. **Temporal Robustness**: Isolation Forest detects multivariate outliers
2. **Statistical Rigor**: Robust Z-score uses median/MAD instead of mean/std

### Isolation Forest
```
Algorithm: Isolation Forest (Scikit-learn)
Parameters:
  - contamination=0.01 (assume ~1% anomalies)
  - random_state=42 (reproducibility)
  
Features: Weekly_Sales, Temperature, Fuel_Price, CPI, Unemployment, 
          Markdown_Total, Size, Type_encoded, IsHoliday
          
Output: Binary flag (-1 for anomaly, 1 for normal)
```

### Robust Z-Score
```
Calculation:
  1. Rolling Median (4-week window by Store-Dept)
  2. Rolling MAD = Median(|sales - rolling_median|)
  3. Robust Z = 0.6745 * (sales - median) / MAD
  4. Flag if |Robust Z| > 3.5
  
Interpretation: MAD-based Z-score is resistant to extreme outliers
```

### Anomaly Handling
- Anomalous sales replaced with median sales for that Store-Dept combination
- Creates `Weekly_Sales_Clean` variable used in downstream analysis
- Preserves dates and features for temporal analysis

## 3. Seasonal & Temporal Analysis

### Decomposition Approach
```
Aggregate weekly sales = Trend + Seasonal + Holiday + Irregular

Components:
  - Trend: 13-week moving average
  - Seasonal: Month-to-month variation
  - Holiday: IsHoliday flag impact
  - Irregular: Residuals after trend removal
```

### Holiday Effect Quantification
```
Method: Group-by comparison
  - Holiday weeks: mean(sales | IsHoliday=TRUE)
  - Normal weeks: mean(sales | IsHoliday=FALSE)
  - Impact = (Holiday Mean - Normal Mean) / Normal Mean * 100%
  
Results: 15-20% average uplift in holiday weeks across clusters
```

### Seasonal Patterns
```
Method: Month-based aggregation with store type stratification
  - Group by Month and store Type
  - Calculate mean sales per group
  - Visualize trends across calendar year
  
Insights: Clear peaks in Nov/Dec (holiday), dips in Jan (post-holiday)
```

## 4. Customer Segmentation via Clustering

### Feature Selection
Aggregate data to Store-Department level:
```
Features:
  - avg_sales: Mean weekly sales
  - sales_std: Sales volatility
  - sales_cv: Coefficient of variation (std/mean)
  - holiday_share: % of weeks flagged as holiday
  - markdown_avg: Average markdown intensity
  - size: Store size (first value, constant per store)
  - type_encoded: One-hot encoded store type
```

### Clustering Algorithm
```
Algorithm: K-Means with Scikit-learn

Preprocessing:
  - Fill NaN values with feature median
  - One-hot encode categorical variables (Type A/B/C)
  - StandardScaler: Normalize all features to μ=0, σ=1

Hyperparameter Selection:
  - Test K = 2 to 6 clusters
  - Silhouette score metric: range -1 to +1 (higher better)
  - Select K with maximum silhouette score
  
Typical Result: K = 5 with silhouette ≈ 0.38 (moderate quality)
```

### Dimensionality Reduction
```
Algorithm: PCA (Principal Component Analysis)
Purpose: Visualize high-dimensional cluster assignments

Process:
  - Fit PCA(n_components=2) on standardized features
  - Project clusters into 2D space
  - Color by cluster assignment
  
Interpretation: Each axis represents linear combination of original features
```

### Cluster Quality Metrics

**Silhouette Score**
```
Formula: S = (b - a) / max(a, b)
  - a: mean distance to points in same cluster
  - b: mean distance to points in nearest different cluster
  
Interpretation:
  - S > 0.5: Strong clusters
  - 0.3 < S < 0.5: Moderate clusters
  - S < 0.2: Weak clusters (overlapping)
```

**Davies-Bouldin Index**
```
Formula: DB = (1/k) * Σ max{(σᵢ + σⱼ) / d(cᵢ, cⱼ)}
  - σ: within-cluster distance
  - d: between-cluster centroid distance
  
Interpretation:
  - Lower is better
  - DB < 1.5: Good separation
  - DB > 2: Poor separation
```

**Calinski-Harabasz Index**
```
Formula: CH = (SS_between / SS_within) * (n - k) / (k - 1)
  - SS_between: between-cluster sum of squares
  - SS_within: within-cluster sum of squares
  
Interpretation: Higher values indicate denser, better-separated clusters
```

## 5. Market Basket Analysis (Co-Movement Proxy)

### Methodology

Given lack of customer-level transaction data, we infer product associations via:

```
Definition: Departments that move together within store-weeks

Procedure:
  1. For each store-week, identify departments with above-median sales
  2. Treat above-median departments as a "basket"
  3. Apply association rule mining (Apriori-like analysis)
  
Metrics:
  - Support: % of baskets containing item
  - Confidence: P(consequent | antecedent)
  - Lift: Confidence / P(consequent), ratio of association to independence
```

### Rule Generation
```
Algorithm: Brute-force enumeration of pairs

For each department pair (i, j):
  - Support(i→j) = count(i and j together) / total baskets
  - Confidence(i→j) = count(i and j) / count(i)
  - Lift(i→j) = Confidence(i→j) / Support(j)
  
Ranking: Sort by Lift descending (strongest associations first)
```

### Application
- **Cross-Selling**: Bundle departments with high lift
- **Joint Promotions**: Target pairs with high confidence
- **Store Layout**: Co-located departments with strong lift
- **Inventory**: Coordinate stock for associated departments

## 6. Demand Forecasting

### Model Architecture
```
Pipeline:
  1. Data Preprocessing
     - Categorical encoding (Store, Dept, Type, Month, Season)
     - Feature engineering (lags, moving averages)
     - Missing value imputation
  
  2. Feature Transformation
     - OneHotEncoder for categorical variables
     - StandardScaler for numeric variables
  
  3. Model Training
     - RandomForestRegressor(n_estimators=200, random_state=42)
     - Train on 130 weeks; validate on 26 weeks (time-based split)
```

### Feature Engineering

**Lag Features** (Temporal Dependencies)
```
For each Store-Dept pair, create lagged sales:
  - Lag_1: Sales from 1 week ago
  - Lag_2: Sales from 2 weeks ago
  - Lag_4: Sales from 4 weeks ago (month-over-month)
  - Lag_13: Sales from 13 weeks ago (year-over-year)
  - Lag_52: Sales from 52 weeks ago (seasonal year-over-year)
  
Rationale: Capture autoregressive patterns and seasonality
```

**Moving Average Features**
```
Rolling windows:
  - RM_4: 4-week rolling mean (short-term momentum)
  - RM_13: 13-week rolling mean (long-term trend)
  
Calculation: RM = mean(sales[t-1:t-4]) for RM_4 (use t-1 to avoid leakage)
```

**Categorical Features**
```
- Store: Identifier for store-specific patterns
- Dept: Department-specific baseline demand
- Type: Store type effects (A/B/C)
- Month: Month-of-year seasonality
- Season: Macro seasonal effects
```

**External Features**
```
- Size: Store size (square footage)
- Temperature: Regional temperature
- Fuel_Price: Weekly fuel prices
- CPI: Consumer Price Index (inflation)
- Unemployment: Regional unemployment rate
- Markdown_Total: Promotional intensity
- IsHoliday: Holiday flag (binary)
```

### Model Selection: Why Random Forest?

```
Advantages:
  1. Handles non-linear relationships
  2. Captures feature interactions
  3. Robust to outliers and scaling
  4. Provides feature importance rankings
  5. Works with mixed feature types (categorical + continuous)
  6. Minimal hyperparameter tuning required

Alternative Considered:
  - ARIMA: Assumes linear relationships, assumes stationarity
  - Prophet: Better for univariate trends; doesn't leverage external features
  - Neural Networks: May overfit on smaller datasets; harder to interpret
```

### Training & Validation

```
Data Split:
  - Training: All data before Week 131 (104 weeks + feature engineering lag)
  - Validation: Week 131-156 (26 weeks / ~6 months)
  - Rationale: Time-based split reflects real deployment scenario
  
Cross-Validation: Not used (time-series don't shuffle; order matters)

Hyperparameters:
  - n_estimators=200: Sufficient trees without overfitting
  - random_state=42: Reproducibility
  - n_jobs=-1: Parallel processing for speed
```

### Performance Metrics

**Mean Absolute Error (MAE)**
```
Formula: MAE = (1/n) * Σ |actual - predicted|
Interpretation: Average $ prediction error (same scale as sales)
Typical: $5,000-6,000 on test set
```

**Root Mean Squared Error (RMSE)**
```
Formula: RMSE = √[(1/n) * Σ (actual - predicted)²]
Interpretation: Penalizes large errors more; $ scale
Typical: $9,000-11,000 on test set
```

**Mean Absolute Percentage Error (MAPE)**
```
Formula: MAPE = (1/n) * Σ |actual - predicted| / |actual|
Interpretation: Percentage accuracy; independent of scale
Target: < 20% good, < 15% excellent
Typical: 14-18% on test set
```

## 7. External Factors Analysis

### Correlation Analysis
```
Method: Pearson correlation coefficient
  
Formula: r = Σ[(xᵢ - μₓ)(yᵢ - μᵧ)] / √[Σ(xᵢ - μₓ)² * Σ(yᵢ - μᵧ)²]

Interpretation:
  - r > 0.5: Strong positive relationship
  - 0.3 < r < 0.5: Moderate relationship
  - r < 0.2: Weak/negligible relationship
  
Findings:
  - Store Size: r ≈ 0.55 (strong)
  - Markdown Total: r ≈ 0.42 (moderate)
  - CPI: r ≈ -0.05 (weak)
  - Unemployment: r ≈ -0.08 (weak)
  - Temperature: r ≈ 0.12 (weak)
  - Fuel Price: r ≈ 0.15 (weak)
```

### Store Type Comparison
```
Method: Group-by aggregation and statistical testing

Comparison:
  - Group data by store Type (A, B, C)
  - Calculate mean and std for key metrics
  - Visualize distribution differences
  
Interpretation: Identifies store-type specific patterns
```

## 8. Personalization Strategies

### Cluster Profiling
```
For each cluster:
  1. Calculate mean/median for key metrics
     - avg_sales: Average weekly sales
     - markdown_avg: Average markdown spend
     - holiday_share: % holiday weeks
     - sales_cv: Volatility
  
  2. Classify cluster tier
     - Premium: High sales, low volatility
     - High-Volatility: Variable sales, need stabilization
     - Holiday-Sensitive: Strong holiday effect
     - Steady-State: Consistent, predictable demand
  
  3. Formulate strategy
     - Premium: Maintain service, loyalty focus
     - High-Volatility: Frequent promotions, buffer stock
     - Holiday-Sensitive: Seasonal inventory, holiday marketing
     - Steady-State: Efficiency focus, minimal promotions
```

## 9. Inventory Management Framework

### Economic Order Quantity (EOQ) Model
```
Components:
  1. Lead Time: Weeks between order and receipt (typically 3-4 weeks)
  2. Reorder Point: Sales * Lead_Time + Safety_Stock
  3. Max Stock: EOQ + Safety_Stock
  4. Safety Stock: 1.96 * σ * √Lead_Time (95% service level)

Calculation:
  - Reorder Point = μ_demand * L + 1.96 * σ * √L
  - Max Stock = (μ_demand * (L + S)) + Buffer
  - Inventory Turnover = 52 * μ_demand / Max_Stock
  
Application: Varies by cluster; high-turnover vs steady-state strategies
```

## 10. Model Evaluation & Validation

### Cross-Validation Strategy
```
Not applicable for time-series (order matters)

Instead: Time-based train-test split
  - Training set: Weeks 1-130
  - Test set: Weeks 131-156
  - Reflects real deployment: predict future given past
```

### Residual Analysis
```
Examine forecast errors:
  1. Histogram: Should be approximately normal
  2. ACF/PACF: Check for autocorrelation in residuals
  3. Time plot: Identify systematic bias (e.g., consistently underforecasting)
  4. Cluster-specific: Assess fairness across segments
```

## 11. Implementation Considerations

### Data Pipeline
```
1. Raw Data Ingestion: Weekly batch from sales systems
2. Quality Checks: Anomaly flags, completeness validation
3. Feature Engineering: Generate lags, aggregates, temporal features
4. Model Scoring: Batch predictions for all Store-Dept combinations
5. Output: Forecasts delivered to inventory management system
```

### Model Monitoring
```
1. Weekly Accuracy Tracking: Calculate MAPE on new data
2. Alert Thresholds: Trigger retraining if MAPE > 20%
3. Drift Detection: Monitor feature distributions for shifts
4. Feedback Loops: Capture actual outcomes vs predictions
5. Quarterly Reviews: Full model retraining with latest data
```

## References

- scikit-learn documentation: https://scikit-learn.org/
- Isolation Forest paper: Liu et al., 2008
- Robust Statistics: Huber & Ronchetti, 2009
- Forecasting Best Practices: Hyndman & Athanasopoulos, 2021

---
**Version**: 1.0  
**Last Updated**: May 2025
