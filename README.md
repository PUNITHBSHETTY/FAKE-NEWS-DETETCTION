# AI-Powered Fake News Detection System

An AI-powered fake news detection system developed using Machine Learning and Natural Language Processing (NLP) to classify news articles as **Fake News** or **True News**.

## Project Overview

The system processes news articles using text preprocessing and TF-IDF vectorization, then applies multiple machine learning classification algorithms to identify whether a news article is fake or genuine.

## Technologies Used

- Python
- Pandas
- NLTK
- Scikit-learn
- Matplotlib
- TF-IDF Vectorization
- Natural Language Processing (NLP)
- Machine Learning

## Machine Learning Models

The following models were implemented and evaluated:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest
- Neural Network (MLP)

## Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 98.70% |
| KNN | 69.35% |
| Random Forest | 99.78% |
| Neural Network | 99.02% |

**Best Performing Model: Random Forest — 99.78% accuracy**

## Dataset

The project uses separate datasets containing fake and true news articles:

- `Fake.csv`
- `True.csv`

The datasets contain news article text and related information used for training and evaluation.

## Workflow

1. Load the dataset
2. Combine fake and true news data
3. Assign labels
4. Shuffle the dataset
5. Clean and preprocess text
6. Apply TF-IDF vectorization
7. Split the dataset into training and testing sets
8. Train multiple machine learning models
9. Evaluate model accuracy
10. Select the best-performing model
11. Predict whether new news is Fake or True

## Project Structure

```text
FAKE-NEWS-DETETCTION/
│
├── DATASETS/
│   ├── Fake.csv
│   └── True.csv
│
├── NOTEBOOK/
│   └── main.py
│
└── REPORT/
    ├── accuracy_graph.png
    └── Project Report
