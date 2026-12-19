from pathlib import Path

import streamlit as st
import pandas as pd
import joblib

# -----------------------------------------------------------------------------
# 1. Load the Exported Assets
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent

@st.cache_resource
def load_assets():
    model = joblib.load(BASE_DIR / 'rf_model.pkl')
    rob_scaler = joblib.load(BASE_DIR / 'rob_scaler.pkl')
    minmax_scaler = joblib.load(BASE_DIR / 'minmax_scaler.pkl')
    model_columns = joblib.load(BASE_DIR / 'model_columns.pkl')
    return model, rob_scaler, minmax_scaler, model_columns

model, rob_scaler, minmax_scaler, model_columns = load_assets()

# -----------------------------------------------------------------------------
# 2. Define the Preprocessing Pipeline
# -----------------------------------------------------------------------------
def preprocess_data(df):
    # Copy data to avoid altering the original upload
    data = df.copy()
    
    # Drop irrelevant columns if they exist
    droplist = ["Application_ID", "Registration_Code", "Student_ID"]
    data.drop(columns=[col for col in droplist if col in data.columns], inplace=True)
    
    # Fill missing values (using standard defaults from your notebook)
    if "Previous qualification" in data.columns:
        data["Previous qualification"] = data["Previous qualification"].fillna("Secondary education")
    
    # Value Mappings
    if "Marital status" in data.columns:
        data["Marital status"] = data["Marital status"].map({
            "single": "Single", "SINGLE": "Single", "Single": "Single",
            "married": "Married", "MARRIED": "Married", "Married": "Married",
            "DIVORCED": "Divorced", "divorced": "Divorced", "Divorced": "Divorced"
        })
        
    binary_maps = {
        "Educational special needs": {"NO": 1, "no": 1, "N": 1, "No": 1, "yes": 0, "Y": 0, "YES": 0, "Yes": 0},
        "Debtor": {"Yes": 0, "No": 1},
        "Displaced": {"Yes": 1, "No": 0},
        "International": {"yes": 1, "Y": 1, "YES": 1, "Yes": 1, "no": 0, "NO": 0, "N": 0, "No": 0},
        "Scholarship holder": {"yes": 1, "Y": 1, "YES": 1, "Yes": 1, "TRUE": 1, "no": 0, "NO": 0, "N": 0, "FALSE": 0, "No": 0},
        "Tuition fees up to date": {"Yes": 1, "No": 0}
    }
    
    for col, mapping in binary_maps.items():
        if col in data.columns:
            data[col] = data[col].map(mapping)
            
    if "Gender" in data.columns:
        data["Gender"] = data["Gender"].map({
            "F": "Female", "female": "Female", "FEMALE": "Female", "Female": "Female",
            "male": "Male", "MALE": "Male", "M": "Male", "Male": "Male"
        })

    # Drop LabelCols 
    LabelCols = ["Father's occupation", "Mother's occupation", "Father's qualification", "Nacionality"]
    data.drop(columns=[col for col in LabelCols if col in data.columns], inplace=True)

    # Scaling
    minmaxCols = ["GDP", "Inflation rate", "Unemployment rate"]
    robustCols = ["Application order", "Previous qualification (grade)", "Admission grade", "Age at enrollment",
                  "Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)", 
                  "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)", 
                  "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)", 
                  "Curricular units 2nd sem (credited)", "Curricular units 2nd sem (enrolled)", 
                  "Curricular units 2nd sem (evaluations)", "Curricular units 2nd sem (approved)", 
                  "Curricular units 2nd sem (grade)", "Curricular units 2nd sem (without evaluations)"]
    
    # Apply saved scalers
    data[minmaxCols] = minmax_scaler.transform(data[minmaxCols])
    data[robustCols] = rob_scaler.transform(data[robustCols])

    # One-Hot Encoding
    OneHotCols = ["Marital status", "Application mode", "Course", "Daytime/evening attendance", 
                  "Previous qualification", "Mother's qualification", "Gender"]
    data = pd.get_dummies(data, columns=[col for col in OneHotCols if col in data.columns], drop_first=True)

    # Align columns exactly with the training set
    data = data.reindex(columns=model_columns, fill_value=0)
    return data

# -----------------------------------------------------------------------------
# 3. Streamlit UI
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Student Status Predictor", layout="wide")
st.title("Edu-Guard Student Status Predictor")
st.write("Upload a CSV file containing student data to predict whether they will Dropout, Enroll, or Graduate.")

uploaded_file = st.file_uploader("Upload Student Data (CSV)", type="csv")

if uploaded_file is not None:
    # Read the data
    input_df = pd.read_csv(uploaded_file)
    st.write("### Raw Input Data")
    st.dataframe(input_df.head())
    
    if st.button("Generate Predictions"):
        with st.spinner("Processing and predicting..."):
            # Preprocess
            processed_df = preprocess_data(input_df)
            
            # Predict
            raw_predictions = model.predict(processed_df)
            
            # Reverse map the target
            target_map = {0: "Dropout", 1: "Enrolled", 2: "Graduate"}
            final_predictions = [target_map[pred] for pred in raw_predictions]
            
            # Display Results
            results_df = input_df.copy()
            results_df['Predicted_Target'] = final_predictions
            
            st.write("### Prediction Results")
            st.dataframe(results_df[['Student_ID', 'Predicted_Target']] if 'Student_ID' in results_df.columns else results_df)
            
            # Allow download
            csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download Predictions as CSV",
                data=csv,
                file_name='student_predictions.csv',
                mime='text/csv',
            )