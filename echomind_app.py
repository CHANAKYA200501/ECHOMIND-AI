import streamlit as st
import numpy as np
import joblib

# -----------------------------
# Load / Create ML Model
# -----------------------------
from sklearn.ensemble import RandomForestClassifier

# Dummy training data (simulated)
X_train = np.array([
    [60, 5, 3, 80],   # normal
    [55, 6, 4, 75],
    [40, 15, 8, 30],  # stressed
    [35, 18, 9, 25],
])
y_train = [0, 0, 1, 1]

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="EchoMind", layout="centered")

st.title("🧠 EchoMind")
st.subheader("AI-Based Silent Stress Detection")

st.markdown(
    "EchoMind analyzes **work behavior patterns** to detect early-stage stress "
    "without using cameras, microphones, or personal questions."
)

st.divider()

# -----------------------------
# Input Section
# -----------------------------
st.header("📊 Simulate User Behavior")

typing_speed = st.slider("Typing Speed (keys/min)", 20, 80, 50)
idle_time = st.slider("Idle Time (%)", 0, 30, 10)
app_switches = st.slider("App Switching Rate (per hour)", 0, 15, 5)
mouse_stability = st.slider("Mouse Stability (%)", 10, 100, 70)

features = np.array([[typing_speed, idle_time, app_switches, mouse_stability]])

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Analyze Stress"):
    stress_prob = model.predict_proba(features)[0][1]
    stress_score = int(stress_prob * 100)

    if stress_score < 40:
        level = "Low"
        suggestion = "You appear focused and stable. Keep going!"
    elif stress_score < 70:
        level = "Medium"
        suggestion = "Some stress signals detected. Consider a short break."
    else:
        level = "High"
        suggestion = "High stress detected. Take a break and reset."

    st.divider()
    st.subheader("🧠 Stress Analysis Result")

    st.metric("Stress Score", f"{stress_score}/100")
    st.write(f"**Stress Level:** {level}")
    st.write(f"**Insight:** {suggestion}")

st.divider()

st.caption(
    "🔐 Privacy-first design: All data is simulated or processed locally. "
    "No keystrokes, camera, or microphone access."
)