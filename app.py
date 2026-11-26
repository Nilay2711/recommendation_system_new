import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv('books_clean.csv')

df['clean_text'] = df['clean_text'].fillna('')


tfidf = TfidfVectorizer(max_features=5000,ngram_range=(1,2))
tfidf_matrix = tfidf.fit_transform(df['clean_text'])

def recommend(item_name, top_n=5):
    index = df[df['title'] == item_name].index[0]

    scores = cosine_similarity(tfidf_matrix[index], tfidf_matrix)[0]

    result = df[['title']].copy()
    result['score'] = scores
    result = result.drop(index)
    result = result.sort_values('score', ascending=False)

    return result['title'].head(top_n).tolist()


st.title('Book Recommendation System')

book = st.selectbox("Select a Book ", df['title'].values)


if st.button("Recommend"):
    books = recommend(book)
    st.write("Recommended Books :")
    for b in books:
        st.write(b)