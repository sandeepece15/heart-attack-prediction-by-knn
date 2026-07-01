import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# LOAD MODEL
# -----------------------------

model = joblib.load("heart_knn_model.pkl")
scaler = joblib.load("heart_scaler.pkl")

# -----------------------------
# CUSTOM CSS
# -----------------------------

st.markdown("""
<style>

html, body{
    background:#f5f7fb;
    font-family:'Segoe UI',sans-serif;
}

.block-container{
    padding-top:1rem;
}

.hero{

    background:linear-gradient(135deg,#c1121f,#780000);
    padding:30px;
    border-radius:18px;
    color:white;
    text-align:center;
    margin-bottom:20px;
    box-shadow:0 10px 25px rgba(0,0,0,.15);

}

.hero h1{
    margin-bottom:5px;
}

.card{

    background:white;
    padding:20px;
    border-radius:18px;
    box-shadow:0px 5px 18px rgba(0,0,0,.08);

}

.stButton>button{

    width:100%;
    height:55px;
    border-radius:12px;
    background:#c1121f;
    color:white;
    font-size:20px;
    font-weight:bold;
    border:none;

}

.stButton>button:hover{

    background:#9d0208;
    color:white;

}

.footer{

text-align:center;
padding:20px;
color:gray;

}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# SIDEBAR
# -----------------------------

with st.sidebar:

    st.title("❤️ Heart Disease Predictor")

    st.markdown("---")

    st.info("""
This application predicts the likelihood of heart disease using a **K-Nearest Neighbors (KNN)** Machine Learning model.

**Dataset:** UCI Heart Disease Dataset

👨‍💻 **Developer:** Sandeep
""")

    with st.expander("📖 Medical Terms"):

        st.markdown("""

### Chest Pain Type

❤️ Typical Angina

💛 Atypical Angina

💙 Non-anginal Pain

🤍 No Symptoms

---

### Maximum Heart Rate

Highest heart rate achieved during exercise.

---

### Exercise Induced Angina

Chest pain while exercising.

---

### Oldpeak

Measures ST depression caused by exercise.

---

### ST Segment Slope

⬆ Upsloping

➖ Flat

⬇ Downsloping

---

### Major Blood Vessels (CA)

Number of major blood vessels observed.

---

### Thal Test

Normal

Fixed Defect

Reversible Defect

""")

# -----------------------------
# HERO SECTION
# -----------------------------

st.markdown("""

<div class="hero">

<h1>❤️ Heart Disease Prediction Dashboard</h1>

<p>
Predict heart disease risk instantly using Machine Learning.
</p>

</div>

""", unsafe_allow_html=True)

# -----------------------------
# INPUT SECTION
# -----------------------------

left,right = st.columns(2)

with left:

    st.subheader("👤 Personal Information")

    age = st.number_input(
        "Age",
        20,
        100,
        45
    )

    gender = st.selectbox(
        "Gender",
        ["Male","Female"]
    )

    sex = 1 if gender=="Male" else 0

    cp_map = {

        "Typical Angina":0,
        "Atypical Angina":1,
        "Non-anginal Pain":2,
        "No Symptoms":3

    }

    chest = st.selectbox(
        "Chest Pain Type",
        list(cp_map.keys())
    )

    cp = cp_map[chest]

    thalach = st.number_input(
        "Maximum Heart Rate",
        min_value=60,
        max_value=220,
        value=150
    )

with right:

    st.subheader("🩺 Medical Information")

    exercise = st.selectbox(
        "Exercise Induced Angina",
        ["No","Yes"]
    )

    exang = 1 if exercise=="Yes" else 0

    oldpeak = st.slider(
        "Exercise-Induced ST Depression (Oldpeak)",
        0.0,
        6.5,
        1.0,
        0.1
    )

    slope_map = {

        "Upsloping":0,
        "Flat":1,
        "Downsloping":2

    }

    slope_name = st.selectbox(
        "ST Segment Slope",
        list(slope_map.keys())
    )

    slope = slope_map[slope_name]

    ca = st.selectbox(
        "Major Blood Vessels (CA)",
        [0,1,2,3,4]
    )

    thal_map = {

        "Unknown":0,
        "Normal":1,
        "Fixed Defect":2,
        "Reversible Defect":3

    }

    thal_name = st.selectbox(
        "Thal Test Result",
        list(thal_map.keys())
    )

    thal = thal_map[thal_name]

st.divider()

predict = st.button("🔍 Predict Heart Disease", use_container_width=True)

# ---------------------------------------------
# PREDICTION
# ---------------------------------------------

if predict:

    input_data = np.array([[
        age,
        sex,
        cp,
        thalach,
        exang,
        oldpeak,
        slope,
        ca,
        thal
    ]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    confidence = float(np.max(probability) * 100)

    st.divider()

    result_col, summary_col = st.columns([2.2,1])

    # =====================================
    # RESULT CARD
    # =====================================

    with result_col:

        if prediction == 1:

            st.error("## ⚠️ High Risk of Heart Disease")

            st.markdown("""
The model predicts that this patient has a **higher likelihood**
of heart disease.

Please consult a qualified cardiologist for proper diagnosis.
""")

        else:

            st.success("## ✅ Low Risk of Heart Disease")

            st.markdown("""
The model predicts a **lower likelihood**
of heart disease.

Maintaining a healthy lifestyle is still recommended.
""")

        st.write("### 🎯 Model Confidence")

        st.progress(int(confidence))

        c1,c2,c3 = st.columns(3)

        with c1:
            st.metric(
                "Confidence",
                f"{confidence:.1f}%"
            )

        with c2:
            st.metric(
                "Prediction",
                "Disease" if prediction==1 else "Healthy"
            )

        with c3:
            st.metric(
                "Algorithm",
                "KNN"
            )

        st.divider()

        st.subheader("📈 Prediction Probability")

        chart = pd.DataFrame(
            {
                "Probability":[
                    probability[0],
                    probability[1]
                ]
            },
            index=[
                "No Disease",
                "Heart Disease"
            ]
        )

        st.bar_chart(chart)

    # =====================================
    # SUMMARY CARD
    # =====================================

    with summary_col:

        st.subheader("📋 Patient Summary")

        summary = pd.DataFrame({

            "Feature":[
                "Age",
                "Gender",
                "Chest Pain",
                "Heart Rate",
                "Exercise Angina",
                "Oldpeak",
                "Slope",
                "Major Vessels",
                "Thal"
            ],

            "Value":[
                age,
                gender,
                chest,
                thalach,
                exercise,
                oldpeak,
                slope_name,
                ca,
                thal_name
            ]

        })

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        st.info(f"""
### 🤖 Prediction

**{'Heart Disease Detected' if prediction==1 else 'No Heart Disease Detected'}**

Confidence:

**{confidence:.2f}%**
""")
        
    st.divider()

    st.subheader("🩺 Personalized Health Recommendations")

    if prediction == 1:

        rec1, rec2 = st.columns(2)

        with rec1:

            st.warning("""
### 🍎 Diet Recommendations

✅ Eat more fruits & vegetables

✅ Reduce saturated fats

✅ Limit processed food

✅ Reduce salt intake

✅ Drink enough water
""")

            st.info("""
### 🚶 Lifestyle Changes

✔ Walk at least 30 minutes daily

✔ Maintain healthy body weight

✔ Quit smoking

✔ Reduce alcohol consumption

✔ Manage stress
""")

        with rec2:

            st.error("""
### ❤️ Medical Advice

• Consult a Cardiologist

• Monitor Blood Pressure

• Monitor Blood Sugar

• Get Cholesterol Checked

• ECG if Recommended
""")

            st.success("""
### 😴 Healthy Habits

😴 Sleep 7-8 hours

🧘 Practice Meditation

🚶 Regular Exercise

💧 Stay Hydrated

🥗 Balanced Diet
""")

    else:

        colA, colB = st.columns(2)

        with colA:

            st.success("""
### 💚 Great News!

Your prediction indicates a lower likelihood of heart disease.

Continue maintaining a healthy lifestyle.
""")

            st.info("""
### 🍎 Healthy Diet

🥗 Eat Green Vegetables

🍎 Fruits Daily

🥜 Healthy Fats

🥛 Low Fat Dairy

🐟 Lean Protein
""")

        with colB:

            st.success("""
### 🏃 Exercise Tips

🚶 Walk Daily

🏋 Exercise 150 min/week

🚴 Cycling

🏊 Swimming

🧘 Yoga
""")

            st.info("""
### ❤️ Prevention Tips

✔ Regular Checkups

✔ Monitor Blood Pressure

✔ Stay Active

✔ Maintain Weight

✔ Good Sleep
""")

st.divider()

# ==========================================
# HEALTH INDICATORS
# ==========================================

st.subheader("📊 Health Indicators")

c1, c2, c3 = st.columns(3)

with c1:

    if age < 40:
        st.metric("Age Risk", "Low 🟢")
    elif age < 60:
        st.metric("Age Risk", "Moderate 🟡")
    else:
        st.metric("Age Risk", "High 🔴")

with c2:

    if thalach > 150:
        st.metric("Heart Rate", "Healthy ❤️")
    else:
        st.metric("Heart Rate", "Monitor ⚠")

with c3:

    if oldpeak < 2:
        st.metric("Stress Indicator", "Normal ✅")
    else:
        st.metric("Stress Indicator", "Elevated ⚠")

st.divider()

st.subheader("📌 Understanding the Result")

st.write("""
The prediction is generated using a **K-Nearest Neighbors (KNN)** Machine Learning model.

The model compares your medical information with similar historical patient records and predicts whether the pattern resembles patients with heart disease.

### Remember

- This prediction is **not a medical diagnosis**.
- Always consult a qualified healthcare professional.
- The application is intended for educational purposes.
""")

# ==========================================
# DOWNLOAD REPORT
# ==========================================

st.divider()

st.subheader("📄 Prediction Report")

report = f"""
===============================
 HEART DISEASE PREDICTION REPORT
===============================

Patient Information
-------------------
Age                : {age}
Gender             : {gender}

Medical Details
---------------
Chest Pain         : {chest}
Maximum Heart Rate : {thalach}
Exercise Angina    : {exercise}
Oldpeak            : {oldpeak}
Slope              : {slope_name}
Major Vessels      : {ca}
Thal Test          : {thal_name}

----------------------------------------

Prediction         : {"Heart Disease Detected" if prediction == 1 else "No Heart Disease Detected"}

Confidence         : {confidence:.2f}%

----------------------------------------

Disclaimer

This prediction is generated using a
Machine Learning model (KNN).

This application is for educational
purposes only and should not replace
professional medical advice.

"""

st.download_button(
    label="📥 Download Prediction Report",
    data=report,
    file_name="Heart_Disease_Report.txt",
    mime="text/plain",
    use_container_width=True
)

# ==========================================
# MODEL INFORMATION
# ==========================================

st.divider()

st.subheader("🤖 Model Information")

m1, m2, m3 = st.columns(3)

with m1:
    st.metric(
        "Algorithm",
        "KNN Classifier"
    )

with m2:
    st.metric(
        "Input Features",
        "9"
    )

with m3:
    st.metric(
        "Scaler",
        "StandardScaler"
    )

# ==========================================
# FAQ
# ==========================================

st.divider()

with st.expander("❓ Frequently Asked Questions"):

    st.markdown("""
### Is this a medical diagnosis?

No.

This application only predicts based on patterns learned from historical data.

---

### Can this replace a doctor?

No.

Always consult a qualified healthcare professional.

---

### Which Machine Learning algorithm is used?

K-Nearest Neighbors (KNN)

---

### Which dataset is used?

UCI Heart Disease Dataset.

---

### How should I interpret the prediction?

A higher probability indicates that your input features are more similar to historical cases of heart disease. It is a prediction—not a diagnosis.
""")

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="

background:linear-gradient(90deg,#c1121f,#780000);
padding:18px;
border-radius:12px;
color:white;
text-align:center;
font-size:17px;

">

<h3>❤️ Heart Disease Prediction Dashboard</h3>

Built with <b>Python</b>, <b>Streamlit</b>, <b>Scikit-Learn</b> and <b>KNN Classifier</b>

<br><br>

👨‍💻 Developed by <b>Sandeep</b>

<br>

© 2026 All Rights Reserved

</div>
""", unsafe_allow_html=True)

st.balloons()