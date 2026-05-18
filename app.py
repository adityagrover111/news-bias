import streamlit as st
import joblib

model = joblib.load('models/model.pkl')
vectorizer = joblib.load('models/vectorizer.pkl')

labels = {0: 'center', 1: 'left', 2: 'right'}

st.title("News Bias Detector")
st.write("Paste a news headline or article below to detect its political bias.")

text = st.text_area("Your text here:")

if st.button("Detect Bias"):
    if text.strip() == "":
        st.warning("Please enter some text.")
    else:
        X = vectorizer.transform([text])
        prediction = model.predict(X)[0]
        st.success(f"Predicted Bias: **{labels[prediction].upper()}**")