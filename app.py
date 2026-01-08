import pickle
from flask import Flask, request, render_template

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open('random_forest_model.pkl', 'rb'))
vectorizer = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))

print("Loaded model type:", type(model))
print("Loaded vectorizer type:", type(vectorizer))


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    data = [message]
    vect = vectorizer.transform(data)
    prediction = model.predict(vect)[0]
    prob = model.predict_proba(vect)[0][1]  # probability of being spam

    result = f"🚫 Spam ({prob*100:.2f}% confidence)" if prediction == 1 else f"✅ Not Spam ({(1-prob)*100:.2f}% confidence)"
    return render_template('index.html', prediction_text=result)



if __name__ == "__main__":
    app.run(debug=True)
