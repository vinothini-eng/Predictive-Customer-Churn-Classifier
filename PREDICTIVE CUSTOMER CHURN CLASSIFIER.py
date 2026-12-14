
# PREDICTIVE CUSTOMER CHURN CLASSIFIER
# Random Forest + XGBoost + SMOTE

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)

# 1. LOAD DATASET

url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

df = pd.read_csv(url)

print("First 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

# 2. DATA CLEANING

# Convert TotalCharges into numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Remove customer ID
df.drop("customerID", axis=1, inplace=True)

# Remove rows with missing target
df.dropna(subset=["Churn"], inplace=True)

print("\nCleaned dataset shape:")
print(df.shape)

# 3. TARGET ENCODING

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

print("\nChurn distribution:")
print(df["Churn"].value_counts())

# 4. SEPARATE FEATURES AND TARGET

X = df.drop("Churn", axis=1)
y = df["Churn"]

# 5. TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# 6. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES

numeric_features = X_train.select_dtypes(
    include=np.number
).columns

categorical_features = X_train.select_dtypes(
    include=["object", "str"]
).columns

print("\nNumerical features:")
print(list(numeric_features))

print("\nCategorical features:")
print(list(categorical_features))

# 7. PREPROCESSING

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 8. RANDOM FOREST MODEL

rf_model = ImbPipeline([
    ("preprocessor", preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        random_state=42,
        n_jobs=1
    ))
])

# 9. XGBOOST MODEL

xgb_model = ImbPipeline([
    ("preprocessor", preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("classifier", XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    ))
])

# 10. CROSS VALIDATION

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

models = {
    "Random Forest": rf_model,
    "XGBoost": xgb_model
}

cv_results = {}

print("\nCROSS VALIDATION RESULTS")

for name, model in models.items():

    print("\nTraining:", name)

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1
    )

    cv_results[name] = scores.mean()

    print("ROC-AUC scores:", scores)
    print("Mean ROC-AUC:", round(scores.mean(), 4))

# 11. TRAIN AND EVALUATE MODELS

results = []
predictions = {}
probabilities = {}
trained_models = {}

for name, model in models.items():

    print("\nFitting:", name)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    predictions[name] = y_pred
    probabilities[name] = y_prob
    trained_models[name] = model

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(y_test, y_pred)

    recall = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)

    roc_auc = roc_auc_score(y_test, y_prob)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    })

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

# 12. MODEL COMPARISON

results_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON")
print(results_df.round(4))

# 13. ROC-AUC CURVE

plt.figure(figsize=(8, 6))

for name, y_prob in probabilities.items():

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_prob
    )

    auc_value = roc_auc_score(y_test, y_prob)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc_value:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    "k--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC-AUC Curve Comparison")
plt.legend()
plt.grid()
plt.show()

# 14. CONFUSION MATRICES

for name, y_pred in predictions.items():

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"]
    )

    plt.title(name + " - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

# 15. FEATURE IMPORTANCE

for name, model in trained_models.items():

    feature_names = (
        model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    importances = (
        model.named_steps["classifier"]
        .feature_importances_
    )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    print("\n", name, "- TOP 10 FEATURES")
    print(importance_df.head(10))

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=importance_df.head(10),
        x="Importance",
        y="Feature"
    )

    plt.title(name + " - Top 10 Feature Importance")
    plt.tight_layout()
    plt.show()

# 16. BEST MODEL

best_model_name = results_df.loc[
    results_df["ROC-AUC"].idxmax(),
    "Model"
]

best_auc = results_df["ROC-AUC"].max()

print("\nBEST MODEL:", best_model_name)
print("BEST ROC-AUC:", round(best_auc, 4))

if best_auc >= 0.80:
    print("Target achieved: ROC-AUC is above 80%.")
else:
    print("ROC-AUC target not achieved yet. Further tuning is needed.")

print("\nCUSTOMER CHURN CLASSIFICATION COMPLETED!")
