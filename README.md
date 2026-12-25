# Fake News Detection System Using Machine Learning and NLP

## Project Overview
This project detects whether a news article is REAL or FAKE using Machine Learning and Natural Language Processing (NLP).

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib
- TF-IDF
- Naive Bayes
- Logistic Regression
- Joblib

## Dataset
WELFake Dataset containing 72,134 news records.

Labels:
- 0 – FAKE
- 1 – REAL

## Machine Learning Models

1. Naive Bayes
2. Logistic Regression

## Model Performance

| Model | Accuracy |
|---|---:|
| Naive Bayes | 86.66% |
| Logistic Regression | 94.92% |

Logistic Regression was selected as the final model.

## Project Structure

```text
Fake_News_Detection/
├── data/
├── src/
├── outputs/
│   ├── plots/
│   ├── reports/
│   └── models/
├── main.py
├── predict.py
├── requirements.txt
└── README.md
```

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run model training:

```bash
python main.py
```

Run news prediction:

```bash
python predict.py
```

Enter news text when prompted to receive a REAL or FAKE prediction.

## Conclusion
The project demonstrates how machine learning and NLP can help classify news articles. Predictions should be independently fact-checked and are not proof that a news article is true or false.

## Author
Vinothini R  
B.Tech Artificial Intelligence and Data Science  
Easwari Engineering College, Chennai