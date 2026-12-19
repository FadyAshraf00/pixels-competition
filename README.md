# Edu-Guard: Student Status Predictor

A machine learning project that predicts whether a student will **Dropout**, remain **Enrolled**, or **Graduate**. It uses a Random Forest classifier (scikit-learn) and has a Streamlit web app.

## Using the app

1. Upload a CSV of student records with the same columns as `test.csv`.
2. Click **Generate Predictions**.
3. View the results and download them as a CSV.

## Run locally

```bash
pip install -r requirements.txt
cd Fady-Ashraf
streamlit run app.py
```

Run the app from inside `Fady-Ashraf/`, because it loads the model files from the current folder.

## Project structure

| Path | Description |
| --- | --- |
| `Fady-Ashraf/app.py` | Streamlit app |
| `Fady-Ashraf/fady-ashraf.ipynb` | Data cleaning and model training |
| `Fady-Ashraf/*.pkl` | Trained model, scalers and column list |
| `train.csv`, `test.csv` | Competition data |
| `submission*.csv` | Prediction submissions |
