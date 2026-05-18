import joblib

# load saved model and vectorizer
model = joblib.load('../models/model.pkl')
vectorizer = joblib.load('../models/vectorizer.pkl')

labels = {0: 'center', 1: 'left', 2: 'right'}

# take user input
text = input("Paste a news article or headline: ")

# vectorize and predict
X = vectorizer.transform([text])
prediction = model.predict(X)[0]

print("Predicted bias:", labels[prediction])