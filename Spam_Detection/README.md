# Scam Shield (SMS spam detection)

## Problem
Spam and phishing texts ("You have won a prize, call 0906...") are easy to fall for. This tool scores a message,
shows *why* it looks suspicious, and can score a whole CSV of messages.

## How it works
- Data: UCI SMS Spam Collection, 5,574 labelled English messages (`sms_spam.csv`, columns `label` 0=ham/1=spam, `text`; 13% spam).
- Features: TF-IDF on word 1-2 grams plus character 2-5 grams.
- Model: logistic regression (class-balanced). It is trained at app start-up (about a second) and cached with `st.cache_resource`; there are no pickled models.
- Explanation: top word/bigram features by `coefficient x tf-idf`, highlighted in the message, plus independent rule-based red flags (links, phone numbers, money, prize and urgency wording).
- App tabs: single message (threshold slider), batch CSV scoring with download, model card.

## Metrics (held-out 20%, 1,115 messages, stratified, seed 42, threshold 0.5)

| Precision | Recall | F1 | Accuracy | Avg. precision |
|---|---|---|---|---|
| 1.000 | 0.960 | 0.979 | 0.995 | 0.991 |

Confusion matrix: 966 legit and 0 false alarms, 6 missed spam and 143 caught. Reproduce with `python Spam_Detection/evaluate.py`.
Caveats: old English SMS only; the dataset contains near-duplicate messages, so real-world numbers will be lower.

## Run
From the repository root: `pip install -r requirements.txt && streamlit run streamlit_app.py`, then open Scam Shield.
Code: `weekend_apps/scam_shield.py` (logic), `views/scam_shield.py` (UI), `tests/test_scam_shield.py`.
