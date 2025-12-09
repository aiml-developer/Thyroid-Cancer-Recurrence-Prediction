import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

DATA_PATH = "dataset.csv"
MODEL_PATH = "thyroid_model.pkl"
META_PATH = "thyroid_meta.pkl"


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]
    return df


@st.cache_resource
def load_model_and_meta():
    model = joblib.load(MODEL_PATH)
    meta = joblib.load(META_PATH)
    return model, meta


def main():
    st.set_page_config(
        page_title="Thyroid Cancer Recurrence Prediction",
        layout="wide"
    )

    st.title("Thyroid Cancer Recurrence Prediction App")

    df = load_data()
    model, meta = load_model_and_meta()
    target_col = meta["target_col"]

    tabs = st.tabs(["Dataset Overview", "Model Performance", "Predict for Patient"])

    # -------- Tab 1 --------
    with tabs[0]:
        st.subheader("Dataset Overview")
        st.dataframe(df.head())

        col1, col2 = st.columns(2)
        with col1:
            st.write(f"Rows: {meta['n_rows']}")
            st.write(f"Columns: {meta['n_cols']}")
            st.write(f"Target column: **{target_col}**")
            st.write("Target distribution:")
            st.write(df[target_col].value_counts())

        with col2:
            if "Age" in df.columns:
                st.write("Age distribution by recurrence")
                fig, ax = plt.subplots(figsize=(5, 4))
                sns.kdeplot(
                    data=df,
                    x="Age",
                    hue=target_col,
                    fill=True,
                    common_norm=False,
                    alpha=0.4,
                    ax=ax,
                )
                st.pyplot(fig)

    # -------- Tab 2 --------
    with tabs[1]:
        st.subheader("Model Performance")
        st.write(f"Accuracy on test set: **{meta['accuracy']:.3f}**")

        report_df = pd.DataFrame(meta["report"]).T
        st.dataframe(report_df)

    # -------- Tab 3 --------
    with tabs[2]:
        st.subheader("Predict Recurrence for a Patient")

        # form fields dynamically from dataset columns (except target)
        feature_cols = [c for c in df.columns if c != target_col]

        with st.form("patient_form"):
            inputs = {}
            left, right = st.columns(2)

            # simple split
            half = len(feature_cols) // 2
            left_cols = feature_cols[:half]
            right_cols = feature_cols[half:]

            for col in left_cols:
                series = df[col]
                if pd.api.types.is_numeric_dtype(series):
                    val = st.number_input(
                        col,
                        float(series.min()),
                        float(series.max()),
                        float(series.median()),
                    )
                else:
                    options = sorted(series.dropna().unique().tolist())
                    val = st.selectbox(col, options)
                inputs[col] = val

            with right:
                for col in right_cols:
                    series = df[col]
                    if pd.api.types.is_numeric_dtype(series):
                        val = st.number_input(
                            col,
                            float(series.min()),
                            float(series.max()),
                            float(series.median()),
                        )
                    else:
                        options = sorted(series.dropna().unique().tolist())
                        val = st.selectbox(col, options)
                    inputs[col] = val

            submitted = st.form_submit_button("Predict Recurrence")

        if submitted:
            input_df = pd.DataFrame([inputs])
            pred = model.predict(input_df)[0]
            proba = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(input_df)[0]

            st.markdown("---")
            st.write(f"Predicted recurrence: **{pred}**")

            if proba is not None:
                labels = model.classes_
                prob_df = pd.DataFrame(
                    {"Class": labels, "Probability": proba}
                ).sort_values("Probability", ascending=False)
                st.write("Prediction probabilities:")
                st.dataframe(prob_df.reset_index(drop=True))


if __name__ == "__main__":
    main()
