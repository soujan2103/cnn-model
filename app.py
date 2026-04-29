import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.title("CNN Text Prediction App")

model = load_model("cnn_model.h5")

def preprocess(text):
    seq = [ord(c) % 100 for c in text]
    return pad_sequences([seq], maxlen=10)

user_input = st.text_input("Enter text:")

if st.button("Predict"):
    if user_input:
        data = preprocess(user_input)
        pred = model.predict(data)
        st.write("Prediction:", float(pred[0][0]))
    else:
        st.warning("Enter text")
