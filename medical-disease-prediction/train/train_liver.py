import os
import sys
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.preprocess import clean_liver_data

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "datasets", "liver.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "liver_model.pkl")


def main():
    df = pd.read_csv(DATA_PATH)
    print("Liver columns:", df.columns.tolist())

    df = clean_liver_data(df)

    target_column = "Dataset"
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in liver dataset.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    unique_values = sorted(y.dropna().unique().tolist())
    if set(unique_values) == {1, 2}:
        y = y.map({1: 1, 2: 0})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("Liver Model Accuracy:", round(accuracy * 100, 2), "%")
    print(classification_report(y_test, y_pred))

    model_package = {
        "model": model,
        "feature_names": list(X.columns),
        "target_name": target_column,
        "disease_name": "Liver Disease"
    }

    joblib.dump(model_package, MODEL_PATH)
    print("Saved:", MODEL_PATH)


if __name__ == "__main__":
    main()