import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Page Configuration
st.set_page_config(page_title="Student Performance AI", layout="wide")

# Title and Intro
st.title("🎓 Student Academic Performance Prediction")
st.markdown("""
This dashboard analyzes student data to identify factors affecting academic performance.
It uses Machine Learning to predict if a student will **Pass** or **Fail**.
""")

# --- LOAD DATA ---
@st.cache_data
def load_data():
    # Path handling to ensure it works from any folder
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, '../data/raw_data.csv')
    df = pd.read_csv(file_path, sep=';')
    return df

df = load_data()

# --- SIDEBAR ---
st.sidebar.header("Project Controls")
show_raw_data = st.sidebar.checkbox("Show Raw Data")

if show_raw_data:
    st.subheader("Raw Dataset")
    st.dataframe(df.head(10))

# --- SECTION 1: VISUALIZATION ---
st.header("📊 Exploratory Data Analysis")

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Grade Distribution")
    fig1, ax1 = plt.subplots()
    sns.histplot(df['G3'], kde=True, bins=20, color='skyblue', ax=ax1)
    ax1.set_xlabel("Final Grade (0-20)")
    st.pyplot(fig1)
    st.info("**Insight:** The grades follow a normal distribution, but notice the spike at 0. These likely represent students who dropped out or failed completely.")

with col2:
    st.subheader("2. Correlation Heatmap")
    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    fig2, ax2 = plt.subplots()
    sns.heatmap(numeric_df.corr()[['G3']].sort_values(by='G3', ascending=False), 
                annot=True, cmap='coolwarm', ax=ax2)
    st.pyplot(fig2)
    st.info("**Insight:** Previous grades (G1, G2) are the strongest predictors. 'Failures' (past class failures) has the strongest negative correlation.")

st.divider()

st.subheader("3. Impact of Higher Education")
col3, col4 = st.columns([2, 1])

with col3:
    fig3, ax3 = plt.subplots(figsize=(6,4))
    sns.boxplot(x='higher', y='G3', data=df, palette='Set2', ax=ax3)
    ax3.set_title("Grades vs. Desire for Higher Education")
    st.pyplot(fig3)

with col4:
    st.write("### Explanation")
    st.markdown("""
    This boxplot compares students who want to go to college (`yes`) vs those who don't (`no`).
    
    * **Yes Group:** The median grade is significantly higher.
    * **No Group:** The grade spread is lower and wider.
    
    **Conclusion:** Student motivation is a key feature for our model.
    """)

# --- SECTION 2: LIVE PREDICTION ---
st.divider()
st.header("🤖 Live Model Performance")

# Check if processed data exists
current_dir = os.path.dirname(os.path.abspath(__file__))
processed_path = os.path.join(current_dir, '../data/processed_data.npz')

if os.path.exists(processed_path):
    data = np.load(processed_path)
    X_train, X_test = data['X_train'], data['X_test']
    y_train, y_test = data['y_train'], data['y_test']

    # Train a quick model live
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    st.success(f"**Model Accuracy on Test Data:** {acc:.2%}")
    
    st.write("The model successfully identifies passing students based on the patterns shown in the charts above.")
else:
    st.warning("Processed data not found. Please run `src/preprocess.py` first.")