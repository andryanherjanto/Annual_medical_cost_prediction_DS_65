import pickle
import numpy as np
import pandas as pd
import streamlit as st
from featurelib import MODEL_COLS, age_to_group

@st.cache_resource
def load_model():
    with open('cost_model.pkl', 'rb') as f:
        return pickle.load(f)

model = load_model()

st.title('Annual Medical Cost Estimator')
st.caption('Estimate based on a public insurance dataset. For learning purposes only, not medical or financial advice.')

col1, col2 = st.columns(2)
with col1:
    age = st.number_input('Age', 0, 100, 45)
    smoker = st.selectbox('Smoker status', ['Never', 'Former', 'Current'])
    has_chronic = int(st.checkbox('Has a chronic condition'))
    systolic_bp = st.number_input('Systolic blood pressure', 60, 190, 118)
    diastolic_bp = st.number_input('Diastolic blood pressure', 40, 120, 74)
    hba1c = st.number_input('HbA1c', 3.0, 12.0, 5.4, step=0.1)
    medication_count = st.number_input('Number of medications', 0, 11, 1)
with col2:
    annual_premium = st.number_input('Annual premium (USD)', 200.0, 11000.0, 460.0, step=10.0)
    total_claims_paid = st.number_input('Total claims paid (USD)', 0.0, 75000.0, 0.0, step=50.0)
    risk_score = st.slider('Risk score (0 to 1)', 0.0, 1.0, 0.5, step=0.01)
    visits_last_year = st.number_input('Doctor visits last year', 0, 25, 2)
    days_hospitalized_last_3yrs = st.number_input('Days hospitalized (last 3 years)', 0, 21, 0)
    total_procedure = st.number_input('Total medical procedures', 0, 22, 0)
    had_major_procedure = int(st.checkbox('Had a major procedure'))

if st.button('Predict'):
    row = pd.DataFrame([{
        'annual_premium': annual_premium, 'total_claims_paid': total_claims_paid, 'risk_score': risk_score,
        'visits_last_year': visits_last_year, 'days_hospitalized_last_3yrs': days_hospitalized_last_3yrs,
        'medication_count': medication_count, 'had_major_procedure': had_major_procedure,
        'total_procedure': total_procedure, 'smoker': smoker, 'age_group': age_to_group(age),
        'has_chronic': has_chronic, 'systolic_bp': systolic_bp, 'diastolic_bp': diastolic_bp, 'hba1c': hba1c,
    }])[MODEL_COLS]
    pred = max(float(model.predict(row)[0]), 0)
    st.metric('Estimated annual medical cost (USD)', f'{pred:,.0f}')
    st.caption(f'Age group used by the model: {age_to_group(age)}. '
               'This model relies heavily on the annual premium, and its predictions are off by about 15% on average.')
