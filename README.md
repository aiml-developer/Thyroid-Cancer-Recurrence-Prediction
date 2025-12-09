# Thyroid Cancer Recurrence Prediction

## Project Overview

This project builds a Machine Learning system to predict the recurrence of thyroid cancer in patients who have already been treated. The goal is to assist clinicians by providing a data-driven risk estimate of whether a thyroid cancer survivor is likely to experience a relapse based on their clinical and demographic information

A Streamlit web application is included to explore the dataset, inspect model performance, and make interactive predictions for new patients using a trained model saved on disk. 

---

## Dataset Information

The project uses a tabular dataset (`dataset.csv`) containing thyroid checkup records for patients diagnosed with thyroid cancer. Each row represents a patient, and the target column is:

- **Recurred**: Indicates whether the cancer has recurred after initial treatment (Yes/No). 

Key input features described in the project PDF include

- **Age**: Age at diagnosis or treatment.  
- **Gender**: Male or female.  
- **Smoking**: Current smoking status.  
- **Hx Smoking**: Smoking history (whether the patient has ever smoked).  
- **Hx Radiothreapy**: History of radiotherapy treatment for any condition.  
- **Thyroid Function**: Thyroid function status (e.g., euthyroid or abnormal).  
- **Physical Examination**: Findings from physical examination.  
- **Adenopathy**: Presence or absence of enlarged lymph nodes in the neck.  
- **Pathology**: Specific type of thyroid cancer from pathology.  
- **Focality**: Unifocal or multifocal tumor presence.  
- **Risk**: Risk category of the cancer based on clinical factors.  
- **T**: Tumor classification (size and local invasion).  
- **N**: Nodal classification (lymph node involvement).  
- **M**: Metastasis classification (distant metastases).  
- **Stage**: Overall cancer stage derived from T, N, and M.  
- **Response**: Response to treatment (e.g., excellent, incomplete, indeterminate).  

---

## Methodology

The core ML workflow is implemented in `model_train.py`, which performs the following steps: 

1. **Data Loading**  
   - Reads `dataset.csv`, cleans column names (trims whitespace), and separates features from the `Recurred` target column. 

2. **Feature Engineering & Preprocessing**  
   - Splits features into numeric and categorical sets using data types.  
   - Applies a `ColumnTransformer` that passes numeric features through unchanged and encodes categorical features using `OneHotEncoder` with `handle_unknown="ignore.

3. **Modeling**  
   - Uses a `RandomForestClassifier` with 200 trees, a fixed random seed, and class weighting set to `"balanced"` to handle class imbalance.  
   - Wraps preprocessing and classifier into a single `Pipeline` to ensure consistent transformations during training and inference

4. **Training & Evaluation**  
   - Splits the data into training and test sets with an 80/20 split and stratification on the target. 
   - Trains the pipeline on the training set and evaluates accuracy and a full classification report on the test set. 

5. **Model Persistence**  
   - Saves the trained pipeline to `thyroid_model.pkl` using `joblib`.  
   - Stores metadata such as accuracy, classification report, target column, feature list, and dataset shape in `thyroid_meta.pkl.

---

## Tech Stack

The project uses the following technologies: 

- **Programming Language**: Python  
- **Core Libraries**:  
  - `pandas` for data loading and manipulation  
  - `scikit-learn` (`RandomForestClassifier`, `Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `train_test_split`, evaluation metrics)  
  - `joblib` for saving and loading trained models and metadata  
- **Visualization**:  
  - `matplotlib` and `seaborn` for exploratory plots in the Streamlit app  
- **Web App Framework**:  
  - `streamlit` for building an interactive browser-based UI  

---

## Installation

Follow these steps to set up the environment locally.

1. **Clone or copy the project folder**  
   Ensure the following files are present in the project root:  
   - `dataset.csv`  
   - `model_train.py`  
   - `app.py`  

2. **Create and activate a virtual environment (recommended)**

Create virtual environment
python -m venv venv

Activate on Windows (PowerShell)
venv\Scripts\Activate.ps1

or on Windows (cmd)
venv\Scripts\activate.bat

or on macOS/Linux
source venv/bin/activate


3. **Install dependencies**  
   Install the required Python packages:

pip install pandas scikit-learn streamlit matplotlib seaborn joblib


---

## Usage

### 1. Train and Save the Model

Before running the app, train the model and generate the serialized files.

python model_train.py


This script will:

- Read `dataset.csv`.  
- Train the preprocessing + RandomForest pipeline.  
- Evaluate the model on a test split.  
- Save:
  - `thyroid_model.pkl` — trained pipeline  
  - `thyroid_meta.pkl` — metadata (accuracy, classification report, target name, shape, etc.)

### 2. Run the Streamlit App

Once the model has been trained and saved, launch the web app:

streamlit run app.py


This command will start a local Streamlit server and open the app in your browser.

---

## Model Training Steps

The detailed steps executed when you run `python model_train.py` are: 

1. **Load Data**  
   - `load_data()` reads `dataset.csv` and standardizes column names.  

2. **Split Features and Target**  
   - Drops the `Recurred` column from the feature matrix `X` and uses it as the target vector `y`.  

3. **Identify Feature Types**  
   - Numeric columns: all `int64` and `float64` columns.  
   - Categorical columns: all `object` and `bool` columns.  

4. **Build Preprocessing + Model Pipeline**  
   - `ColumnTransformer` passes numeric features unchanged and one-hot encodes categorical features.  
   - `RandomForestClassifier` (200 estimators, `class_weight="balanced"`, `random_state=42`) is used as the classifier.  

5. **Train/Test Split and Training**  
   - Uses `train_test_split` with `test_size=0.2`, `random_state=42`, and `stratify=y`.  
   - Fits the pipeline on the training data.  

6. **Evaluation and Saving Artifacts**  
   - Computes test accuracy and classification report via `accuracy_score` and `classification_report`.  
   - Saves the fitted pipeline to `thyroid_model.pkl` and metadata to `thyroid_meta.pkl` using `joblib.dump`.  

---

## Results

The exact numeric evaluation metrics are stored in the metadata file and displayed in the app rather than hard-coded in this README.md

- The **test accuracy** is computed during training and stored as `meta["accuracy"]`.  
- A detailed **classification report** (precision, recall, F1-score, and support per class) is stored as `meta["report"]` and shown as a table in the Streamlit interface.  

The Streamlit app presents:

- Dataset head and basic statistics (row count, column count, target distribution).  
- A kernel density plot of age distribution by recurrence status (if the `Age` column is present).  
- The test accuracy and classification report table.  
- Predicted class and probability distribution for user-entered patient data.

---

## Demo

When the Streamlit app is running, it provides three main tabs. 

1. **Dataset Overview**  
   - Displays the first few rows of the dataset.  
   - Shows dataset size (rows and columns), target column name, and class distribution of `Recurred`.  
   - Visualizes age distribution by recurrence status using a KDE plot (if `Age` exists).  

2. **Model Performance**  
   - Shows overall test accuracy retrieved from `thyroid_meta.pkl`.  
   - Renders the stored classification report as a DataFrame for inspection.  

3. **Predict for Patient**  
   - Dynamically builds input widgets for all feature columns except the target.  
   - Numeric features use `number_input` with min, max, and median from the dataset; categorical features use `selectbox` with observed categories.  
   - On form submission, the app:  
     - Creates a single-row DataFrame with the entered values.  
     - Uses the loaded pipeline (`thyroid_model.pkl`) to generate a prediction.  
     - Optionally displays class probabilities if `predict_proba` is available.  

<video src="https://github.com/user-attachments/assets/9ff29cd1-3ac9-4e59-9d23-a7909ccd4209" controls width="700"></video>

---

## Conclusion

This project demonstrates an end-to-end Machine Learning workflow for predicting thyroid cancer recurrence, from data loading and preprocessing to model training, evaluation, and deployment via an interactive Streamlit application.

The modular structure—separating training (`model_train.py`) from inference and visualization (`app.py`)—makes it straightforward to retrain the model on updated data and immediately serve new predictions through the existing web interface. 


