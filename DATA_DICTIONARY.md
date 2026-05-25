# Data Dictionary: Retail Analytics Project

## Source Datasets

### 1. Sales Data (sales data-set.csv)
Weekly sales information for each store-department combination.

| Field | Type | Description |
|-------|------|-------------|
| Store | Integer | Store identifier (1-45) |
| Dept | Integer | Department identifier (1-99) |
| Date | Date | Week ending date (DD/MM/YYYY format) |
| Weekly_Sales | Float | Weekly sales revenue in dollars |
| IsHoliday | Boolean | Flag indicating holiday week |

**Notes**: 
- ~422,000 total records covering 156 weeks (Feb 2010 - Oct 2012)
- Some departments are not present in all stores
- Sales may include negative values (returns/adjustments)

### 2. Features Data (Features data-set.csv)
External economic and promotional factors by store-week.

| Field | Type | Description |
|-------|------|-------------|
| Store | Integer | Store identifier (1-45) |
| Date | Date | Week ending date (DD/MM/YYYY format) |
| Temperature | Float | Average weekly temperature (Fahrenheit) |
| Fuel_Price | Float | Weekly fuel price ($/gallon) |
| MarkDown1 | Float | Promotional event type 1 (binary indicator, NA if absent) |
| MarkDown2 | Float | Promotional event type 2 (binary indicator, NA if absent) |
| MarkDown3 | Float | Promotional event type 3 (binary indicator, NA if absent) |
| MarkDown4 | Float | Promotional event type 4 (binary indicator, NA if absent) |
| MarkDown5 | Float | Promotional event type 5 (binary indicator, NA if absent) |
| CPI | Float | Consumer Price Index (regional) |
| Unemployment | Float | Regional unemployment rate (%) |
| IsHoliday | Boolean | Flag indicating holiday week |

**Notes**:
- MarkDown columns are sparse; NA values treated as 0 (no promotion)
- Temperature varies by region/season
- Fuel prices relatively stable over period, range $2.4 - $3.0
- CPI shows gradual inflation trend
- Unemployment reflects 2010-2012 economic recovery period

### 3. Stores Data (stores data-set.csv)
Store-level metadata.

| Field | Type | Description |
|-------|------|-------------|
| Store | Integer | Store identifier (1-45) |
| Type | Categorical | Store type (A, B, or C) |
| Size | Integer | Store size (square footage) |

**Notes**:
- Type A: 17 stores, ~200K avg size (supercenters)
- Type B: 20 stores, ~120K avg size (traditional supermarkets)
- Type C: 8 stores, ~40K avg size (neighborhood stores)
- Size ranges from ~35K to ~220K square feet

## Engineered Features (Created in Analysis)

| Field | Derivation | Purpose |
|-------|-----------|---------|
| Markdown_Total | Sum of MarkDown1-5 | Aggregate promotional intensity |
| Month | Extract from Date | Seasonal patterns |
| Season | Map Month to {Winter, Spring, Summer, Fall} | Macro seasonality |
| Rolling_Median_4 | 4-week rolling median by Store-Dept | Baseline for anomaly detection |
| Rolling_MAD_4 | 4-week rolling MAD by Store-Dept | Volatility baseline |
| Robust_Z | (Sales - Median) / (0.6745 × MAD) | Standardized anomaly score |
| Weekly_Sales_Clean | Sales with anomalies replaced by median | Cleaned target variable |
| Lag_1, Lag_2, Lag_4, Lag_13, Lag_52 | Previous weeks' sales by Store-Dept | Autoregressive features |
| RM_4, RM_13 | 4-week & 13-week rolling mean | Momentum features |
| Cluster | K-means assignment | Behavioral segment |

## Data Quality Notes

### Missing Values
- MarkDown columns: ~70% missing (treated as 0 promotion)
- Sales: No missing values in raw data
- Features: Minimal missing; CPI/Unemployment consistent across stores

### Outliers & Anomalies
- 1.5% flagged as anomalies via Isolation Forest + Robust Z-score
- Holiday weeks show 15-20% sales uplift (expected, not anomalous)
- Zero sales in some Dept-Store combinations (small departments)

### Data Consistency
- Dates: Consistent weekly intervals starting Friday/Saturday
- Stores: All 45 stores have continuous records
- Currency: All monetary values in USD

## Analysis Workflow

1. **Load & Merge**: Combine three sources on Store and Date
2. **Preprocessing**: Handle missing markdowns, extract temporal features
3. **Anomaly Detection**: Flag unusual observations for cleaning
4. **Feature Engineering**: Create lags, moving averages, aggregates
5. **Scaling**: Standardize numeric features for clustering/modeling
6. **Modeling**: Train anomaly detector, clusterer, forecaster
7. **Evaluation**: Assess model quality and business impact
8. **Recommendations**: Generate segment-specific strategies

## References

- **Sales Definition**: Revenue net of returns/adjustments
- **Holiday Flag**: Includes major holidays (Thanksgiving, Christmas, New Year, etc.)
- **Markdowns**: Promotional event indicators; specific categories vary by store
- **CPI**: Consumer Price Index tracks inflation; varies by region
- **Temperature**: Average for week; affects purchasing patterns (e.g., seasonal items)

---
**Version**: 1.0  
**Last Updated**: May 2025
