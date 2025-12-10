import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Salary Prediction", layout="centered")
st.title("Salary Prediction using Random Forest")

# Load model, columns, and category lists
try:
    model = joblib.load("model.pkl")
    columns = joblib.load("columns.pkl")          # dummy-encoded columns
    job_titles = joblib.load("job_titles.pkl")    # all Job Titles
    genders = joblib.load("genders.pkl")          # all Genders
    edu_levels = joblib.load("edu_levels.pkl")    # all Education Levels
except Exception as e:
    st.error(f"Error loading required files: {e}")
    st.stop()

# ---------------------- UI INPUTS ----------------------

age = st.number_input("Age", min_value=18, max_value=70, step=1)

gender = st.selectbox("Gender", genders)

education = st.selectbox("Education Level", edu_levels)

job_title = st.selectbox("Job Title", job_titles)

experience = st.number_input("Years of Experience", min_value=0, max_value=40)

# ---------------------- PREDICTION ----------------------

if st.button("Predict Salary"):

    # Build raw input DataFrame
    df_input = pd.DataFrame({
        "Age": [age],
        "Gender": [gender],
        "Education Level": [education],
        "Job Title": [job_title],
        "Years of Experience": [experience]
    })

    # One-Hot Encoding (same as training)
    df_encoded = pd.get_dummies(df_input)

    # Align columns with training data
    df_encoded = df_encoded.reindex(columns=columns, fill_value=0)

    try:
        prediction = model.predict(df_encoded)[0]
        st.success(f"Predicted Salary: {prediction}")
    except Exception as e:
        st.error(f"Prediction Error: {e}")
