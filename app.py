from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]  # same order as in training
MODEL_PATH = Path(__file__).parent / "model.joblib"

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Would this passenger have survived?")
st.write("Choose the passenger details, then press Predict.")

try:
    model = load_model()
except FileNotFoundError:
    st.error("The model file is missing. Run train_model.py to create it.")
    st.stop()
except Exception:
    st.error("The model could not be loaded. Check the package versions in requirements.txt.")
    st.stop()

pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age (years)", 1, 80, 30)
fare = st.slider("Fare paid (pounds)", 0, 500, 30)

if st.button("Predict", type="primary"):
    row = pd.DataFrame([[pclass, int(sex == "female"), age, fare]], columns=FEATURES)
    try:
        chance = model.predict_proba(row)[0][1]
    except Exception:
        st.error("A prediction could not be made for these inputs. Change them and try again.")
        st.stop()
    st.metric("Estimated chance of survival", f"{chance:.0%}")
    st.progress(float(chance))
    st.write("Likely to survive." if chance >= 0.5 else "Unlikely to survive.")

st.caption("A decision tree trained on Titanic passenger data (77.7% test accuracy). "
           "This is an educational example of a historical dataset, not advice.")
