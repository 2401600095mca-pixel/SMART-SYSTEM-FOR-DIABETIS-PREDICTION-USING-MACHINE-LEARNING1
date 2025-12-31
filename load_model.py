import pickle

with open('diabetes_model.pkl', 'rb') as f:
    model = pickle.load(f)

print("Model loaded successfully")
# Predict diabetes (0 = No, 1 = Yes)
prediction = model.predict(input_data)

if prediction[0] == 0:
    print("The person is not diabetic.")
else:
    print("The person is diabetic.")
import streamlit as st
import pickle

# Load model
with open('diabetes_model.pkl', 'rb') as f:
    model = pickle.load(f)

st.title("Diabetes Prediction System")

# Input fields
preg = st.number_input("Pregnancies", 0, 20)
glucose = st.number_input("Glucose Level", 0, 200)
bp = st.number_input("Blood Pressure", 0, 140)
skin = st.number_input("Skin Thickness", 0, 100)
insulin = st.number_input("Insulin", 0, 800)
bmi = st.number_input("BMI", 0.0, 70.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 2.5)
age = st.number_input("Age", 0, 120)

if st.button("Predict"):
    input_data = [[preg, glucose, bp, skin, insulin, bmi, dpf, age]]
    prediction = model.predict(input_data)
    
    if prediction[0] == 0:
        st.success("The person is not diabetic.")
    else:
        st.error("The person is diabetic.")
import pickle

# Load model
with open('diabetes_model.pkl', 'rb') as f:
    model = pickle.load(f)

print("Model loaded successfully")

# Example input (replace with real values)
input_data = [[2, 120, 70, 20, 79, 25.6, 0.5, 33]]  # 1 sample

# Make prediction
prediction = model.predict(input_data)

if prediction[0] == 0:
    print("The person is not diabetic.")
else:
    print("The person is diabetic.")

import pickle

# Load model
with open('diabetes_model.pkl', 'rb') as f:
    model = pickle.load(f)

print("Model loaded successfully")

# Example input
input_data = [[2, 120, 70, 20, 79, 25.6, 0.5, 33]]

# Make prediction
prediction = model.predict(input_data)

if prediction[0] == 0:
    print("The person is not diabetic.")
else:
    print("The person is diabetic.")
