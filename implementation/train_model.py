import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import AdaBoostClassifier

# ======================================
# LOAD DATASET
# ======================================

df = pd.read_csv(
    "../data/titanic.csv"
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
# SCALING
# ======================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ======================================
# MODEL
# ======================================

model = AdaBoostClassifier(
    n_estimators=100,
    learning_rate=1.0,
    random_state=42
)

# ======================================
# TRAIN MODEL
# ======================================

model.fit(
    X_train,
    y_train
)

# ======================================
# SAVE MODEL
# ======================================

joblib.dump(
    model,
    "../models/adaboost.pkl"
)

joblib.dump(
    scaler,
    "../models/scaler.pkl"
)

print("AdaBoost model saved successfully")