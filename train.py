# filename: train.py

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
import pickle

def train_model():
    print("Loading spam.csv dataset...")
    # Load dataset
    data = pd.read_csv("spam.csv")

    # Clean data (drop any rows with missing essential fields)
    data = data.dropna(subset=['Category', 'Message'])

    # Map target Category: ham -> 0, spam -> 1
    data['Category'] = data['Category'].map({'ham': 0, 'spam': 1})

    # Split into features and target
    X = data['Message']
    y = data['Category']

    # Split into train and test sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize and fit CountVectorizer
    print("Vectorizing text data...")
    vectorizer = CountVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Initialize and train Multinomial Naive Bayes
    print("Training Multinomial Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    # Evaluate model
    train_acc = model.score(X_train_vec, y_train)
    test_acc = model.score(X_test_vec, y_test)
    print(f"Training Accuracy: {train_acc * 100:.2f}%")
    print(f"Testing Accuracy: {test_acc * 100:.2f}%")

    # Save the model and vectorizer
    with open("naive_bayes_model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("Successfully saved model to naive_bayes_model.pkl and vectorizer to vectorizer.pkl!")

if __name__ == "__main__":
    train_model()
