# Advanced Portfolio Optimization: Statistical & Structural Regularization

## Overview
This quantitative research project explores advanced portfolio optimization techniques designed to overcome the inherent instability of traditional Markowitz Mean-Variance Optimization (MPT). Standard MPT relies heavily on the sample covariance matrix, which is often ill-conditioned and highly sensitive to estimation errors. This leads to erratic weight allocations, poor out-of-sample performance, and excessive portfolio turnover.

To solve this, the project implements two robust, ex-post machine learning techniques:
1. **Statistical Regularization**: Ledoit-Wolf Shrinkage
2. **Structural Regularization**: Hierarchical Risk Parity (HRP)

## Equity Universe & Data
The models are tested on a universe of 12 highly liquid, blue-chip Indian equities (NSE) across diverse sectors:
*   **IT Services**: TCS, INFY, HCLTECH
*   **Metals/Commodities**: TATASTEEL, HINDALCO, JINDALSTEL
*   **Banking & Financials**: HDFCBANK, ICICIBANK, KOTAKBANK
*   **Consumer Goods**: HINDUNILVR, ITC, NESTLEIND

**Timeframe**: January 1, 2021 – December 31, 2025.
Data is fetched via `yfinance`, with monthly returns utilized for covariance shrinkage and daily returns utilized for hierarchical clustering and turnover analysis.

## The Problem: The Ill-Conditioned Matrix
When calculating the sample covariance matrix ($S$) for the 12-stock universe, the matrix exhibits a **Condition Number ($\kappa$) of 52.33**. A high condition number indicates that the matrix is ill-conditioned, meaning even microscopic changes or noise in the input return data will lead to massive fluctuations in the inverse of the covariance matrix, completely destabilizing the "optimal" Max-Sharpe portfolio weights.

## Methodology 1: Statistical Regularization via Ledoit-Wolf Shrinkage
To stabilize the covariance matrix, we implemented the **Ledoit-Wolf Shrinkage Estimator**. This method shrinks the sample covariance matrix ($S$) towards a highly structured, less noisy target matrix ($F$), in this case, a constant correlation matrix. 

$$ \Sigma_{LW} = (1 - \delta)S + \delta F $$

### Key Implementations & Results:
*   **Shrinkage Intensity ($\delta$)**: The algorithm optimally calculated a shrinkage intensity of **0.1729**, meaning 17.29% of the sample matrix was shifted toward the target structured matrix to filter out historical noise.
*   **Stability Improvement**: The condition number ($\kappa$) dropped drastically from **52.33 to 18.15**, making the matrix significantly easier to invert and exponentially more stable.
*   **Sharpe Ratio**: The regularized Maximum Sharpe portfolio achieved a higher training Sharpe ratio (**0.4624**) compared to the unregularized MPT baseline (**0.4406**).

## Methodology 2: Structural Regularization via Hierarchical Risk Parity (HRP)
Standard MPT treats all assets as a single, flat group, ignoring the underlying hierarchical relationships (e.g., sector correlations). **Hierarchical Risk Parity (HRP)** uses unsupervised machine learning to allocate risk based on the structural topology of the assets.

### HRP Algorithm Steps:
1.  **Tree Clustering**: Converted the correlation matrix into a distance matrix $D_{i,j} = \sqrt{0.5 \times (1 - \rho_{i,j})}$. Agglomerative hierarchical clustering (single linkage) was then used to group similar assets.
2.  **Quasi-Diagonalization**: Reorganized the covariance matrix so that highly correlated investments are placed close together along the diagonal.
3.  **Recursive Bisection**: Risk is allocated top-down. The algorithm splits the sorted items in half recursively, assigning capital based on inverse variance weighting between the clusters rather than inverting the entire covariance matrix.

### Cluster Discovery (Unsupervised):
Without any manual sector labeling, the HRP dendrogram successfully discovered distinct statistical risk blocks:
*   **Cluster 1 (IT Services)**: TCS, INFY, HCLTECH grouped early and tightly.
*   **Cluster 2 (Metals)**: TATASTEEL, JINDALSTEL, HINDALCO.
*   **Cluster 3 (Banking/Consumer)**: HDFCBANK, ICICIBANK, KOTAKBANK, HINDUNILVR.

## Portfolio Turnover & Stress Testing
A rolling window approach (252-day lookback) was used to compare the daily rebalancing turnover of the HRP portfolio versus the standard MPT portfolio. 

### Key Findings:
| Metric | HRP (Regularized) | MPT (Standard) |
| :--- | :--- | :--- |
| **Average Daily Turnover** | 0.0119 | 0.0525 |
| **Cumulative Turnover** | 11.77 | 51.62 |
| **Turnover Volatility (Std Dev)** | 0.0253 | 0.0408 |

*   **Banking Crisis Sensitivity (Nov 2024 - Apr 2025)**: During a period of mild banking stress and declining free cash flow, the traditional MPT model failed to diversify. It misinterpreted volatility drops, leading to extreme weight concentrations and erratic turnover spikes.
*   **HRP Robustness**: Because HRP distributes capital across *clusters* rather than individual assets, it maintained stable exposure to IT and Metals even when Banking stocks became volatile. The result is a dramatically smoother turnover curve.

## Conclusion
Mathematical optimization without regularization is a recipe for overfitting in financial markets. Traditional models memorize past anomalies, leading to portfolios that cannot survive out-of-sample variance. By utilizing Ledoit-Wolf shrinkage and Hierarchical Risk Parity, this project demonstrates that structural and statistical regularization reduces transaction costs (via ~80% lower turnover), improves tax efficiency, and provides superior protection against sudden sector rotations.

## Repository Structure

```text
├── main.ipynb                # Python script containing LW Shrinkage and HRP algorithms
├── report.pdf                # Technical summary, heatmaps, dendrograms, and turnover plots
└── README.md                 # Project documentation
```

### Dependencies
*   `numpy` & `pandas` - Matrix operations and time-series data manipulation
*   `scipy` - Hierarchical clustering, distance metrics, and SLQSP optimization
*   `yfinance` - Equity data ingestion
*   `matplotlib` - Dendrogram, heatmap, and equity turnover visualization