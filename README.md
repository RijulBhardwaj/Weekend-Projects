<div align="center">

# Weekend Projects

**Small, self-contained ML and web experiments, built end to end over weekends.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/github/license/RijulBhardwaj/Weekend-Projects)

</div>

## Projects

| Project | What it is | Status |
|---|---|---|
| [Spam_Detection](Spam_Detection/) | SMS spam classifier (TF-IDF + Naive Bayes / Logistic Regression) with a Streamlit UI | Working, verified |
| [Action filters for images using RNNs](Action%20filters%20for%20images%20using%20RNNs%20via%20Tensorflow%20%26%20Keras/) | Seven image filters plus a BiLSTM row-sequence model, Streamlit app | Code complete; not benchmarked, no trained weights |
| [Movie Recommendation using KNN](Movie%20Recommendation%20using%20KNN%20via%20Scikit%20Learn%2C%20Seaborn/) | KNN recommender | Placeholder (empty `main.py`) |
| [cat-platform](cat-platform/) | Static JS exam-practice prototype | Partial, does not run |

## Spam detection

- **Problem:** classify SMS messages as spam or ham.
- **Approach:** TF-IDF features, then Multinomial Naive Bayes and Logistic Regression, compared on one stratified 80/20 split (UCI SMS Spam Collection, 5,574 messages).
- **Result (measured, `python evaluate.py`):** accuracy 0.973 (Naive Bayes) and 0.974 (Logistic Regression); spam precision 1.000, spam recall about 0.80.

```mermaid
flowchart LR
  A[UCI SMS data] --> B[TF-IDF]
  B --> C[Naive Bayes]
  B --> D[Logistic Regression]
  C --> E[Streamlit predict UI]
  D --> E
```

### Quickstart

```bash
cd Spam_Detection
pip install -r requirements.txt
python evaluate.py              # prints the metrics above
streamlit run spam_detector.py  # opens the UI
```

## RNN image filters

- **Problem:** apply artistic filters to images and explore treating an image as a sequence of rows for an LSTM.
- **Approach:** seven OpenCV presets (sketch, watercolor, oil painting, cartoon, vintage, edge enhance, emboss) plus a Bidirectional-LSTM model definition and trainer.
- **Result:** no accuracy or speed numbers have been measured; the app's UI is the deliverable.

```bash
cd "Action filters for images using RNNs via Tensorflow & Keras"
pip install -r requirements.txt   # Python 3.9-3.11
streamlit run image_filter_app.py
```

## Roadmap

- Implement the movie recommender and add a Streamlit demo
- Benchmark the RNN filter model on a real image set
- Finish or remove `cat-platform`

## Notes

- Repo-level tooling under `.claude/` is personal agent configuration, unrelated to the projects.
- Licensed MIT (see `LICENSE`).
