# ================== IMPORTS ==================
import pandas as pd
import numpy as np
import pickle
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# ================== PAGE CONFIG ==================
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="💉",
    layout="centered"
)

# ================== STYLISH COLORFUL CSS ==================
st.markdown("""
<style>

/* ====== APP BACKGROUND ====== */
.stApp {
    background: linear-gradient(
        135deg,
        #dff6ff 0%,
        #eefcff 40%,
        #ffffff 100%
    );
    font-family: 'Segoe UI', sans-serif;
}

/* ====== MAIN TITLE ====== */
h1 {
    text-align: center;
    font-size: 48px;
    font-weight: 800;
    background: linear-gradient(90deg, #1e90ff, #00bfa6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Subtitle */
p {
    font-size: 18px;
    color: #555;
}

/* ====== CARD SECTION ====== */
.section {
    background: rgba(255, 255, 255, 0.9);
    backdrop-filter: blur(10px);
    padding: 30px;
    border-radius: 22px;
    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.08);
    margin-bottom: 30px;
}

/* ====== INPUT BOX ====== */
input {
    background-color: #f4faff !important;
    border-radius: 14px !important;
    border: 1px solid #cfe8ff !important;
    padding: 10px !important;
}

/* ====== BUTTON ====== */
.stButton > button {
    background: linear-gradient(90deg, #1e90ff, #00c9a7);
    color: white;
    font-size: 22px;
    font-weight: 600;
    height: 3.2em;
    width: 100%;
    border-radius: 18px;
    border: none;
    box-shadow: 0 10px 25px rgba(30, 144, 255, 0.35);
    transition: all 0.3s ease-in-out;
}

.stButton > button:hover {
    transform: translateY(-2px) scale(1.02);
    box-shadow: 0 15px 30px rgba(0, 201, 167, 0.45);
}

/* ====== ALERTS ====== */
.stAlert {
    border-radius: 16px;
    font-size: 20px;
}

/* ====== METRICS ====== */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #f0fbff, #ffffff);
    padding: 18px;
    border-radius: 16px;
    box-shadow: 0 8px 18px rgba(0,0,0,0.08);
}

/* ====== SIDEBAR ====== */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e90ff, #00bfa6);
    color: white;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] p {
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ================== SIDEBAR ==================
st.sidebar.title("🩺 Diabetes Prediction App")
st.sidebar.info("Machine Learning based Diabetes Risk Prediction")

# ================== DATA LOADING ==================
data = pd.read_csv("C:/Users/nares/Downloads/diabetis.csv")

cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for c in cols:
    data[c] = data[c].replace(0, data[c].median())

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# ================== TRAIN TEST SPLIT ==================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================== SCALING ==================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ================== MODEL ==================
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ================== TITLE ==================
st.markdown("<h1>🩺 Diabetes Prediction System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Enter patient health details</p>", unsafe_allow_html=True)

# ================== INPUT SECTION ==================
st.markdown("<div class='section'>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    preg = st.number_input("🤰 Pregnancies", 0, 20, 0)
    glucose = st.number_input("🧪 Glucose Level", 0, 300, 120)
    bp = st.number_input("❤️ Blood Pressure", 0, 200, 70)
    skin = st.number_input("📏 Skin Thickness", 0, 100, 20)

with col2:
    insulin = st.number_input("💉 Insulin Level", 0, 900, 79)
    bmi = st.number_input("⚖️ BMI", 0.0, 70.0, 25.6)
    dpf = st.number_input("🧬 Diabetes Pedigree Function", 0.0, 2.5, 0.5)
    age = st.number_input("🎂 Age", 0, 120, 33)

st.markdown("</div>", unsafe_allow_html=True)

# ================== PREDICTION ==================
if st.button("🔍 Predict Diabetes"):
    input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    st.markdown("<div class='section'>", unsafe_allow_html=True)

    if prediction == 1:
        st.error("⚠️ High Risk: Person is likely DIABETIC")
    else:
        st.success("✅ Low Risk: Person is NOT diabetic")

    st.metric("Diabetic Probability", f"{probability[1]*100:.2f}%")
    st.metric("Not Diabetic Probability", f"{probability[0]*100:.2f}%")

    st.markdown("</div>", unsafe_allow_html=True)

# ================== FOOTER ==================
st.markdown(
    "<p style='text-align:center;color:gray;'>© 2025 Diabetes Prediction System | Machine Learning Project</p>",
    unsafe_allow_html=True
)
