"""Print test metrics for both models on the same 80/20 stratified split used for training."""
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("sms_spam.csv")
Xtr, Xte, ytr, yte = train_test_split(df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])
for name, clf in [("Naive Bayes", MultinomialNB()), ("Logistic Regression", LogisticRegression(max_iter=1000))]:
    m = Pipeline([("tfidf", TfidfVectorizer(stop_words="english")), ("clf", clf)]).fit(Xtr, ytr)
    print(name); print(classification_report(yte, m.predict(Xte), target_names=["ham", "spam"], digits=3))
