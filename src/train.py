import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
import joblib

# load cleaned data
df = pd.read_csv('../data/clean_data.csv')

# encode labels
le = LabelEncoder()
df['label'] = le.fit_transform(df['rating'])

# convert article text to numbers using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['text'])

# split data: 80% for training, 20% for testing
# random_state=42 locks the split so it's the same every time we run
X_train, X_test, y_train, y_test = train_test_split(X, df['label'], test_size=0.2, random_state=42)

# naive bayes: counts word frequencies and guesses based on which words appear most in each category
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
y_pred = nb_model.predict(X_test)
print("Naive Bayes:", accuracy_score(y_test, y_pred))

# logistic regression: assigns weights to words, stronger signal words matter more than weak ones
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
y_pred = lr_model.predict(X_test)
print("Logistic Regression:", accuracy_score(y_test, y_pred))

# random forest: builds 100 decision trees each on random subsets, majority vote wins
rf_model = RandomForestClassifier(n_estimators=100)
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)
print("Random Forest:", accuracy_score(y_test, y_pred))

# save the best model and vectorizer
joblib.dump(lr_model, '../models/model.pkl')
joblib.dump(vectorizer, '../models/vectorizer.pkl')
print("Model saved!")