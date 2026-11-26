# Book Recommendation System

Content-based book recommender built with TF-IDF and cosine similarity, with a Streamlit UI.

## Dataset
GoodReads 100k Books (Kaggle): https://www.kaggle.com/datasets/mdhamani/goodreads-books-100k

## Files
- main.ipynb : preprocessing, TF-IDF, similarity, recommend function
- app.py : Streamlit app
- books_clean.csv : cleaned data used by the app
- requirements.txt : libraries needed

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Deployed app
https://recommendation-system-new-t1zj.onrender.com/