import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

st.title("🚢 Titanic Survival Prediction App")
st.write("Enter passenger details below to predict survival chance.")

@st.cache_resource
def load_model():
    return joblib.load('titanic_model.pkl')

try:
    model = load_model()
except Exception:
    st.error("Model file 'titanic_model.pkl' not found.")

pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3], index=2)
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", min_value=1, max_value=80, value=25)
sibsp = st.number_input("Siblings / Spouses Aboard (SibSp)", min_value=0, max_value=8, value=0)
parch = st.number_input("Parents / Children Aboard (Parch)", min_value=0, max_value=6, value=0)
fare = st.number_input("Ticket Fare ($)", min_value=0.0, max_value=500.0, value=32.0)
embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

sex_encoded = 1 if sex == "male" else 0
embarked_dict = {"S": 0, "C": 1, "Q": 2}
embarked_encoded = embarked_dict[embarked]

if st.button("Predict Survival"):
    features = np.array([[pclass, sex_encoded, age, sibsp, parch, fare, embarked_encoded]])
    prediction = model.predict(features)
    
    if prediction[0] == 1:
        st.success("🎉 Outcome: Passenger SURVIVED!")
    else:
        st.error("⚠️ Outcome: Passenger DID NOT SURVIVE.")
