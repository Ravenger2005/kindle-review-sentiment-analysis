import streamlit as st
import pickle

model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

st.title("Kindle Sentiment Analysis App")

review = st.text_area("Enter Review")

if st.button("Predict"):

    review_tfidf = tfidf.transform([review]).toarray()

    prediction = model.predict(review_tfidf)

    if prediction[0] == 1:
        st.success("Positive Review 😊")
    else:
        st.error("Negative Review 😞")