import pickle

vectorizer = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))

print("Loaded vectorizer type:", type(vectorizer))