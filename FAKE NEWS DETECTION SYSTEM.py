# FAKE NEWS DETECTION SYSTEM USING MACHINE LEARNING & NLP

# IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (accuracy_score,classification_report,confusion_matrix)

# LOAD DATASET

file_path = r"C:\Users\Hp\Downloads\fake_news_dataset.csv"

df = pd.read_csv(file_path)

print("FIRST 5 RECORDS")

print(df.head())

# DATASET INFORMATION

print("\nDATASET INFORMATION")

print(df.info())

print("\nDATASET SHAPE")

print(df.shape)

# CHECK MISSING VALUES

print("\nMISSING VALUES")

print(df.isnull().sum())

# Remove missing values

df = df.dropna()

# DATA VISUALIZATION

sns.set_style("whitegrid")

# FAKE VS REAL NEWS DISTRIBUTION

plt.figure(figsize=(7,5))

sns.countplot(
    x=df['label']
)

plt.title(
    "Fake vs Real News Distribution",
    fontsize=18,
    fontweight='bold'
)

plt.xlabel("News Category")
plt.ylabel("Count")

plt.grid(True)

plt.show()

# PIE CHART

label_counts = df['label'].value_counts()

plt.figure(figsize=(7,7))

plt.pie(
    label_counts,
    labels=label_counts.index,
    autopct='%1.1f%%',
    startangle=90
)

plt.title(
    "Fake and Real News Percentage",
    fontsize=18,
    fontweight='bold'
)

plt.show()

# NEWS LENGTH ANALYSIS

df['news_length'] = df['text'].apply(len)

plt.figure(figsize=(9,5))

sns.histplot(
    df['news_length'],
    bins=30,
    kde=True
)

plt.title(
    "News Length Distribution",
    fontsize=18,
    fontweight='bold'
)

plt.xlabel("News Length")
plt.ylabel("Frequency")

plt.grid(True)

plt.show()

# BOXPLOT OF NEWS LENGTH

plt.figure(figsize=(8,5))

sns.boxplot(
    x=df['label'],
    y=df['news_length']
)

plt.title(
    "News Length by Category",
    fontsize=18,
    fontweight='bold'
)

plt.xlabel("News Category")
plt.ylabel("News Length")

plt.grid(True)

plt.show()

# TEXT PREPROCESSING

# Function to clean text

def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove punctuation
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)

    # Remove numbers
    text = re.sub(r'\w*\d\w*', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)

    return text

# Apply cleaning function

df['text'] = df['text'].apply(clean_text)

print("\nCLEANED TEXT SAMPLE")

print(df['text'].head())

# FEATURE SELECTION

X = df['text']

y = df['label']

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

print("TRAINING DATA SIZE")

print(X_train.shape)

print("TESTING DATA SIZE")

print(X_test.shape)

# TF-IDF VECTORIZATION

tfidf = TfidfVectorizer(
    stop_words='english',
    max_df=0.7
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF TRAIN DATA SHAPE")

print(X_train_tfidf.shape)

# MACHINE LEARNING MODELS

models = {

    "Passive Aggressive Classifier":
        PassiveAggressiveClassifier(max_iter=50),

    "Naive Bayes":
        MultinomialNB(),

    "Logistic Regression":
        LogisticRegression(max_iter=1000)
}

# MODEL TRAINING

best_accuracy = 0
best_model = None

for name, model in models.items():

    print("MODEL :", name)

    # Train model

    model.fit(
        X_train_tfidf,
        y_train
    )

    # Prediction

    y_pred = model.predict(X_test_tfidf)

    # Accuracy

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    print("\nAccuracy :", accuracy)

    # Classification Report

    print("\nCLASSIFICATION REPORT")

    print(classification_report(
        y_test,
        y_pred
    ))

    # Confusion Matrix

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    print("\nCONFUSION MATRIX")

    print(cm)

    # Confusion Matrix Heatmap

    plt.figure(figsize=(6,5))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title(
        name + " Confusion Matrix",
        fontsize=16,
        fontweight='bold'
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.show()

    # Store best model

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model

# ACCURACY COMPARISON

model_names = []
accuracies = []

for name, model in models.items():

    pred = model.predict(X_test_tfidf)

    acc = accuracy_score(y_test, pred)

    model_names.append(name)
    accuracies.append(acc)

plt.figure(figsize=(8,5))

plt.bar(
    model_names,
    accuracies
)

plt.title(
    "Model Accuracy Comparison",
    fontsize=18,
    fontweight='bold'
)

plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")

plt.ylim(0.8, 1.0)

plt.grid(True)

plt.show()

# TEST WITH NEW NEWS

sample_news = [

    "The government announced a new scholarship program for students.",

    "Aliens landed in New York and took control of the city."
]

# Convert to vector

sample_vector = tfidf.transform(sample_news)

# Predict

prediction = best_model.predict(sample_vector)

print("NEW NEWS PREDICTION")

for i in range(len(sample_news)):

    print("\nNEWS :", sample_news[i])

    if prediction[i] == 'FAKE':
        print("PREDICTION : FAKE NEWS")

    else:
        print("PREDICTION : REAL NEWS")