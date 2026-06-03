import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="AdaBoost Titanic Classifier",
    page_icon="🚢",
    layout="wide"
)

# ======================================
# LOAD CSS
# ======================================

def load_css(file_name):

    with open(file_name) as f:

        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

# ======================================
# LOAD DATA
# ======================================

df = pd.read_csv(
    "data/titanic.csv"
)

# ======================================
# HANDLE MISSING VALUES
# ======================================

df["age"] = df["age"].fillna(
    df["age"].median()
)

df["fare"] = df["fare"].fillna(
    df["fare"].median()
)

df["embarked"] = df["embarked"].fillna(
    df["embarked"].mode()[0]
)

# ======================================
# SELECT COLUMNS
# ======================================

df = df[
    [
        "pclass",
        "sex",
        "age",
        "sibsp",
        "parch",
        "fare",
        "embarked",
        "survived"
    ]
]

# ======================================
# ENCODING
# ======================================

df = pd.get_dummies(
    df,
    drop_first=True
)

# ======================================
# FEATURES & TARGET
# ======================================

X = df.drop(
    "survived",
    axis=1
)

y = df["survived"]

# ======================================
# TRAIN TEST SPLIT
# ======================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ======================================
# LOAD MODEL & SCALER
# ======================================

model = joblib.load(
    "models/adaboost.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)

# ======================================
# SCALE DATA
# ======================================

X_test = scaler.transform(X_test)

# ======================================
# PREDICTIONS
# ======================================

y_pred = model.predict(X_test)

# ======================================
# METRICS
# ======================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

# ======================================
# HEADER
# ======================================

st.markdown("""
<div class="main-header">

<h1>🚢 AdaBoost Titanic Classifier</h1>

<p>
Titanic Survival Prediction using Machine Learning
</p>

</div>
""", unsafe_allow_html=True)

# ======================================
# SIDEBAR
# ======================================

st.sidebar.title("⚙️ Hyperparameters")

n_estimators = st.sidebar.slider(
    "Number of Estimators",
    10,
    500,
    100
)

learning_rate = st.sidebar.slider(
    "Learning Rate",
    0.1,
    5.0,
    1.0
)

# ======================================
# CUSTOM MODEL
# ======================================

custom_model = AdaBoostClassifier(
    n_estimators=n_estimators,
    learning_rate=learning_rate,
    random_state=42
)

# ======================================
# SCALE TRAIN DATA
# ======================================

X_train_scaled = scaler.transform(X_train)

# ======================================
# TRAIN MODEL
# ======================================

custom_model.fit(
    X_train_scaled,
    y_train
)

# ======================================
# SIDEBAR PREDICTION
# ======================================

st.sidebar.markdown("---")

st.sidebar.title("🚢 Survival Prediction")

pclass = st.sidebar.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.sidebar.selectbox(
    "Sex",
    ["male", "female"]
)

age = st.sidebar.slider(
    "Age",
    1,
    80,
    25
)

sibsp = st.sidebar.slider(
    "Siblings/Spouse",
    0,
    8,
    0
)

parch = st.sidebar.slider(
    "Parents/Children",
    0,
    6,
    0
)

fare = st.sidebar.slider(
    "Fare",
    0.0,
    600.0,
    50.0
)

embarked = st.sidebar.selectbox(
    "Embarked",
    ["Q", "S", "C"]
)

# ======================================
# INPUT DATAFRAME
# ======================================

input_df = pd.DataFrame({

    "pclass": [pclass],

    "age": [age],

    "sibsp": [sibsp],

    "parch": [parch],

    "fare": [fare],

    "sex_male": [
        1 if sex == "male" else 0
    ],

    "embarked_Q": [
        1 if embarked == "Q" else 0
    ],

    "embarked_S": [
        1 if embarked == "S" else 0
    ]

})

# ======================================
# MATCH TRAINING COLUMNS
# ======================================

input_df = input_df.reindex(
    columns=X.columns,
    fill_value=0
)

# ======================================
# PREDICTION
# ======================================

if st.sidebar.button("Predict Survival"):

    input_scaled = scaler.transform(
        input_df
    )

    prediction = custom_model.predict(
        input_scaled
    )[0]

    result = (
        "Survived"
        if prediction == 1
        else "Not Survived"
    )

    st.sidebar.markdown(
        f"""
        <div class="prediction-box">

        Prediction Result

        <br><br>

        <h2>{result}</h2>

        </div>
        """,
        unsafe_allow_html=True
    )

# ======================================
# DASHBOARD
# ======================================

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("📊 Dataset Summary")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Rows",
    df.shape[0]
)

c2.metric(
    "Columns",
    df.shape[1]
)

c3.metric(
    "Classes",
    len(df["survived"].unique())
)

c4.metric(
    "Accuracy",
    f"{accuracy:.2f}"
)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ======================================
# DATASET PREVIEW
# ======================================

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("📋 Dataset Preview")

st.dataframe(
    df.head(10)
)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ======================================
# VISUALIZATION
# ======================================

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("🚢 Survival Count")

fig, ax = plt.subplots(figsize=(8,5))

sns.countplot(
    x=df["survived"],
    palette="magma"
)

st.pyplot(fig)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ======================================
# CONFUSION MATRIX
# ======================================

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("🧩 Confusion Matrix")

cm = confusion_matrix(
    y_test,
    y_pred
)

fig, ax = plt.subplots(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Purples"
)

st.pyplot(fig)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ======================================
# METRICS
# ======================================

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("📈 Evaluation Metrics")

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Accuracy",
    f"{accuracy:.2f}"
)

m2.metric(
    "Precision",
    f"{precision:.2f}"
)

m3.metric(
    "Recall",
    f"{recall:.2f}"
)

m4.metric(
    "F1 Score",
    f"{f1:.2f}"
)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)