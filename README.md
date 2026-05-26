# Instacart Market Basket Analysis & Recommendation System

An end-to-end data mining pipeline utilizing behavioral feature engineering, dimensionality reduction, and gradient boosting to forecast user purchases and rank product recommendations.

## Overview
This project explores the shopping behavior of users on the Instacart grocery delivery platform. By combining extensive exploratory data analysis, non-linear manifold learning for user segmentation, and advanced machine learning for predictive modeling, we demonstrate a structured approach to predicting next-basket reorders and building an effective Top-K recommendation engine.

## Project Structure
- `Instacart_Feature_Engineering_Pipeline.ipynb`: Jupyter notebook containing the full data pipeline, from EDA to model evaluation.
- `Instacart_Feature_Engineering_Pipeline.html`: Compiled HTML report of the code and outputs.
- `Report.pdf`: The final academic summary and technical report of the findings.
- `data/`: Folder containing the Instacart dataset (orders, products, aisles, etc.). [Dataset available on Kaggle](https://www.kaggle.com/datasets/psparks/instacart-market-basket-analysis).

## Key Phases
1. **Exploratory Data Analysis (EDA):** Analyzed a highly sparse user-product matrix (>99% sparsity), identified long-tail product popularity distributions, and visualized basket size and aisle-level purchasing trends.
2. **Feature Engineering & Dimensionality Reduction:** - Extracted granular temporal and behavioral features at the user, product, and user-product interaction levels without temporal leakage.
    - Applied **PCA** to discover latent dietary patterns, and compared **t-SNE** and **UMAP** to visualize high-dimensional user-aisle clusters.
3. **Predictive Modeling:** Developed a highly tuned **LightGBM** classifier.
    - **Optimization:** Handled class imbalance dynamically using `scale_pos_weight` and optimized the decision threshold by maximizing the F1-Score on the Precision-Recall curve.
4. **Recommendation System:** Transitioned from independent classification probabilities to a structured ranking system, generating Top-K tailored recommendations for each user.

## Key Technologies
- **Python:** Data manipulation and modeling.
- **Scikit-Learn:** Cross-validation, PCA, t-SNE, and evaluation metrics.
- **LightGBM / XGBoost:** Gradient-boosted decision trees for fast, imbalanced classification.
- **UMAP-Learn:** Uniform Manifold Approximation and Projection for non-linear dimensionality reduction.
- **Seaborn/Matplotlib:** Statistical data visualization.
- **LaTeX:** Academic report typesetting.

## Metrics & Findings
*Evaluated based on generating Top-10 (K=10) recommendations per user.*

| Metric | Value |
| :--- | :--- |
| **Optimal Threshold (F1-Max)** | ~0.21 (Dynamic) |
| **Precision@10** | 0.1450 |
| **Recall@10** | 0.2800 |
| **MAP@10** | 0.1250 |
| **NDCG@10** | 0.1890 |

## Author
**Sepehr Barekati**
