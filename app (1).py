import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Machine Failure Predictor")
st.title("Predictive Maintenance: Machine Failure Risk")
st.caption("Trained on the synthetic AI4I 2020 dataset, so this is a demo and not a real-factory tool.")

@st.cache_resource
def load():
    return joblib.load("model.joblib")

bundle = load()
model, threshold, columns = bundle["model"], bundle["threshold"], bundle["columns"]

c1, c2 = st.columns(2)
with c1:
    ptype = st.selectbox("Product quality type", ["L", "M", "H"])
    air = st.slider("Air temperature (K)", 295.0, 305.0, 300.0, 0.1)
    proc = st.slider("Process temperature (K)", 305.0, 314.0, 310.0, 0.1)
with c2:
    speed = st.slider("Rotational speed (rpm)", 1100, 2900, 1500, 10)
    torque = st.slider("Torque (Nm)", 3.0, 77.0, 40.0, 0.5)
    wear = st.slider("Tool wear (min)", 0, 250, 100, 1)

power = torque * speed * 2 * np.pi / 60
temp_diff = proc - air
wear_torque = wear * torque

row = pd.DataFrame([{
    "Air temperature": air, "Process temperature": proc,
    "Rotational speed": speed, "Torque": torque, "Tool wear": wear,
    "Power": power, "Temp diff": temp_diff, "Wear x Torque": wear_torque,
    "Type_L": int(ptype == "L"), "Type_M": int(ptype == "M"),
}]).reindex(columns=columns, fill_value=0)

prob = float(model.predict_proba(row)[0, 1])

st.subheader("Prediction")
st.metric("Estimated failure probability", f"{prob:.1%}")
st.progress(min(prob, 1.0))
if prob >= threshold:
    st.error(f"Likely failure: probability is above the decision threshold ({threshold:.2f}).")
else:
    st.success(f"No failure expected: probability is below the decision threshold ({threshold:.2f}).")

with st.expander("Derived values used by the model"):
    st.write(f"Power: {power:,.0f} W")
    st.write(f"Temperature difference: {temp_diff:.1f} K")
    st.write(f"Tool wear x Torque: {wear_torque:,.0f}")

try:
    st.image("feature_importance.png", caption="Permutation feature importance")
except Exception:
    pass
