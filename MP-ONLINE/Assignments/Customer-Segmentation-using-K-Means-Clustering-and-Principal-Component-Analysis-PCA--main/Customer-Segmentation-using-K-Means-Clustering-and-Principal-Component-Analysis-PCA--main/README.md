<div align="center">
  
# Customer Segmentation using AI-ML
### *K-Means Clustering and Principal Component Analysis (PCA)*

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-green.svg)](https://pandas.pydata.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Data_Visualization-yellow.svg)](https://matplotlib.org/)

</div>

---

## Objective

The primary objective of this project is to perform **Customer Segmentation** leveraging the **K-Means Clustering** algorithm and to visualize the identified customer groups using **Principal Component Analysis (PCA)**. 

Customer segmentation is a critical business strategy that helps organizations understand purchasing behavior, enabling them to design highly personalized marketing campaigns for distinct customer groups.

---

## Dataset Overview

**Source**: [Mall Customer Segmentation Dataset (Kaggle)](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

The dataset contains customer demographic and spending information collected by a shopping mall.

| Feature | Description |
|:---------|:------------|
| **CustomerID** | Unique customer identifier |
| **Gender** | Male / Female |
| **Age** | Age of the customer |
| **Annual Income** | Annual income (in thousand dollars `k$`) |
| **Spending Score** | Spending score (1-100) assigned by the mall based on behavior |

---

## Project Workflow

### 1. Data Understanding & Preprocessing
- Loaded the dataset using **Pandas**.
- Identified numerical and categorical features.
- Cleaned the data by removing irrelevant columns (e.g., `CustomerID`).
- Encoded categorical variables using `LabelEncoder`.
- Standardized numerical features using `StandardScaler` to ensure uniform scaling.

### 2. Model Development: Elbow Method
To determine the optimal number of customer clusters, we utilized the **Elbow Method**. 
Different values of *K (1–10)* were evaluated using **WCSS (Within Cluster Sum of Squares)**. The optimal number of clusters was found at the "elbow" point of the curve.

<div align="center">
  <img src="elbow_curve.png" alt="Elbow Curve" width="600"/>
</div>

Selected Number of Clusters: **`K = 5`**

---

### 3. K-Means Clustering & Segmentation
The K-Means algorithm grouped customers into 5 distinct clusters based on their Annual Income, Spending Score, Age, and Gender.

<div align="center">
  <img src="customer_clusters.png" alt="Customer Clusters" width="600"/>
</div>

### 4. Dimensionality Reduction with PCA
To effectively visualize multidimensional data in a 2D space, **Principal Component Analysis (PCA)** was applied. This reduced the dataset into two principal components while retaining the most vital variance and information.

<div align="center">
  <img src="pca_clusters.png" alt="PCA Clusters" width="600"/>
</div>

---

## Key Observations

1. **Optimal Clustering**: The Elbow Curve indicates that **K = 5** is the most appropriate number of customer clusters.
2. **Behavioral Patterns**: Customers belonging to the same cluster exhibit highly similar spending behaviors and annual income.
3. **Effective Visualization**: PCA successfully reduced the multidimensional dataset into two principal components, preserving essential structural information.
4. **Actionable Insights**: Segmentation enables businesses to precisely identify premium customers, budget-conscious consumers, and potential high-spending demographics.

---

## Business Applications

Implementing customer segmentation opens doors to numerous strategic advantages:
- **Personalized Marketing**
- **Customer Loyalty Programs**
- **Product Recommendation Systems**
- **Targeted Discount Campaigns**
- **Sales Forecasting & Customer Retention**

---

## Technology Stack & Libraries

- **Language**: Python
- **Data Manipulation**: `pandas`, `numpy`
- **Data Visualization**: `matplotlib`
- **Machine Learning**: `scikit-learn` (`StandardScaler`, `LabelEncoder`, `KMeans`, `PCA`)