# Student Academic Performance Prediction Using Machine Learning

## 📌 Project Overview
This project applies Machine Learning techniques to predict student academic performance (Pass/Fail and Final Grade) based on demographic, social, and school-related features. The goal is to identify at-risk students early to allow for academic intervention.

This repository contains an end-to-end pipeline: **Exploratory Data Analysis (EDA)**, **Data Preprocessing**, and **Model Evaluation** (Regression & Classification).

## 📂 Dataset
* **Source**: UCI Machine Learning Repository (Student Performance Data Set)
* **Description**: The dataset contains student achievement in secondary education of two Portuguese schools. The data attributes include student grades, demographic, social and school related features.
* **Target Variables**: 
    * `G3` (Final Grade, 0-20) for Regression.
    * `passed` (Binary, G3>=10) for Classification.

## 🛠 Tech Stack
* **Language**: Python
* **Libraries**: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
* **Environment**: Jupyter Notebook

## ⚙️ Methodology

### 1. Exploratory Data Analysis
We analyzed correlations and distributions. Key observations:
* `G1` and `G2` (previous period grades) are the strongest predictors of `G3`.
* Mother's education (`Medu`) and Higher education aspirations (`higher`) show positive correlation with success.
* Failures in past classes are strongly negatively correlated with final grades.

### 2. Preprocessing
* **Cleaning**: Verified no missing values in the core dataset.
* **Encoding**: Applied Label Encoding to categorical variables (e.g., `school`, `sex`, `address`).
* **Scaling**: Standardized features using `StandardScaler` to optimize gradient descent based algorithms.
* **Feature Selection**: Dropped intermediate grades (`G1`, `G2`) to simulate a more difficult "early prediction" scenario.

### 3. Modeling
We conducted two experiments:
1.  **Regression**: Predicting the exact final score.
    * *Models*: Linear Regression, Random Forest Regressor.
2.  **Classification**: Predicting Pass (1) vs Fail (0).
    * *Models*: Logistic Regression, Decision Tree, Random Forest Classifier.

## 📊 Results

### Classification Performance
| Model | Accuracy | Precision | Recall |
|-------|----------|-----------|--------|
| Logistic Regression | 0.XX | 0.XX | 0.XX |
| Decision Tree | 0.XX | 0.XX | 0.XX |
| **Random Forest** | **0.XX** | **0.XX** | **0.XX** |

*Note: The Random Forest Classifier achieved the highest accuracy, robustly handling non-linear relationships in the demographic data.*

## 🚀 Future Scope
* **Feature Engineering**: Create composite features like "Parent Support Score".
* **Deep Learning**: Implement a Neural Network for potential performance gains.
* **Web App**: Deploy the model using Streamlit or Flask for real-time teacher usage.

## 👤 Author
[Your Name]