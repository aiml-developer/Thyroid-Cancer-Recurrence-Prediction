import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = "dataset.csv"
TARGET_COL = "Recurred"
MODEL_PATH = "thyroid_model.pkl"
META_PATH = "thyroid_meta.pkl"


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def train_and_save():
    df = load_data()

    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "bool"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", clf),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    # save model + meta info
    joblib.dump(model, MODEL_PATH)
    meta = {
        "accuracy": acc,
        "report": report,
        "target_col": TARGET_COL,
        "columns": X.columns.tolist(),
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
    }
    joblib.dump(meta, META_PATH)

    print(f"Model saved to {MODEL_PATH}")
    print(f"Meta saved to {META_PATH}")
    print(f"Accuracy: {acc:.3f}")


if __name__ == "__main__":
    train_and_save()
