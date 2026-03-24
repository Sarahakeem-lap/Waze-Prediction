import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Waze Churn Prediction", page_icon="🚗", layout="wide")

st.markdown("""
    <style>
    input { color: black !important; font-weight: bold; }
    .stNumberInput label, .stSelectbox label { color: #1f1f1f !important; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

# تعديل أسماء الملفات عشان تطابق اللي عندك بالظبط
@st.cache_resource
def load_files():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

try:
    model, scaler = load_files()
except Exception as e:
    st.error(f"⚠️ تأكدي من عمل Run لخلية حفظ الموديل والسكيلر أولاً")

st.title("🚗 توقع بقاء/مغادرة مستخدمي Waze")
st.write("أدخلي بيانات المستخدم بالترتيب الصحيح:")

col1, col2 = st.columns(2)

with col1:
    sessions = st.number_input("Sessions", value=100)
    drives = st.number_input("Drives", value=80)
    total_sessions = st.number_input("Total Sessions", value=150.0)
    n_days_after_onboarding = st.number_input("Days After Onboarding", value=1000)
    driven_km_drives = st.number_input("Driven KM", value=3000.0)

with col2:
    duration_minutes_drives = st.number_input("Duration Minutes", value=1500.0)
    activity_days = st.number_input("Activity Days", min_value=0, max_value=31, value=15)
    driving_days = st.number_input("Driving Days", min_value=0, max_value=31, value=10)
    device = st.selectbox("Device", ["iPhone", "Android"])
    combined_navigations = st.number_input("Combined Navigations", value=60)

if st.button("توقع حالة المستخدم 🔍", use_container_width=True):
    device_encoded = 1 if device == "iPhone" else 0

    # الترتيب مطابق لخلية 36 عندك بالمللي
    input_data = pd.DataFrame([[
        sessions, drives, total_sessions, n_days_after_onboarding,
        driven_km_drives, duration_minutes_drives, activity_days,
        driving_days, device_encoded, combined_navigations
    ]], columns=[
        'sessions', 'drives', 'total_sessions', 'n_days_after_onboarding',
        'driven_km_drives', 'duration_minutes_drives', 'activity_days',
        'driving_days', 'device', 'combined_navigations'
    ])

    try:
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)

        st.markdown("---")
        if prediction[0] == 1:
            st.success("🎉 النتيجة: المستخدم سيستمر في التطبيق (Retained)")
        else:
            st.error("⚠️ النتيجة: المستخدم سيغادر التطبيق (Churned)")

    except Exception as e:
        st.error(f"حصلت مشكلة في التوقع: {e}")
