# Sentiment Analysis Using Machine Learning

## Project Overview

This project develops machine learning models to classify emotions expressed in text comments. Natural Language Processing (NLP) techniques are used to clean and prepare text data, convert text into numerical features, and train classification models.

The project compares two machine learning algorithms:

- **Multinomial Naive Bayes**
- **Support Vector Machine (SVM)** using LinearSVC

The objective is to identify whether a text comment expresses **anger, fear, or joy**.

> Note: This is a three-class emotion classification project, rather than a general positive/negative sentiment classification task.

## Dataset

The project uses the `nlp_dataset.csv` dataset.

| Detail | Description |
|---|---|
| Total records | 5,937 |
| Text column | Comment |
| Target column | Emotion |
| Number of classes | 3 |
| Missing values | None in the original dataset |

### Emotion Categories

- Anger
- Fear
- Joy

The dataset contains a relatively balanced distribution of emotion categories:

| Emotion | Records |
|---|---:|
| Anger | 2,000 |
| Joy | 2,000 |
| Fear | 1,937 |

## Technologies Used

- Python
- Jupyter Notebook
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Naive Bayes
- Support Vector Machine (SVM)

## Project Workflow

### 1. Data Loading and Exploration

- Loaded the dataset using Pandas.
- Examined dataset structure, columns, and data types.
- Checked for missing values and duplicate records.
- Analysed the distribution of emotion categories.

### 2. Text Preprocessing

The text data was cleaned before model training.

Preprocessing included:

- Converting text to lowercase.
- Removing URLs, numbers, and punctuation.
- Tokenizing comments into individual words.
- Removing common English stopwords.
- Preserving important negation words such as "not", "no", and "nor".
- Removing duplicate and empty records after cleaning.

### 3. Feature Extraction

Used **TF-IDF (Term Frequency–Inverse Document Frequency)** to convert text comments into numerical features.

The vectorizer uses:
- Unigrams and bigrams.
- A maximum of 10,000 features.
- Minimum document frequency of 2.
- Sublinear term frequency scaling.

### 4. Model Training

Two classification models were trained using Scikit-learn pipelines.

**Model 1: Multinomial Naive Bayes**

A probabilistic classification algorithm commonly used for text classification tasks.

**Model 2: Support Vector Machine (LinearSVC)**

A linear classification algorithm that learns decision boundaries to distinguish between emotion categories.

### 5. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- Weighted F1-score
- Classification reports
- Confusion matrices

The performance of both models was compared to identify the better-performing classifier.

## Model Performance


| Evaluation Metric | Naive Bayes | SVM |
|---|---:|---:|
| Accuracy | 0.9236 | 0.9559 |
| Weighted Precision | 0.9249 | 0.9558 |
| Weighted Recall | 0.9236 | 0.9559 |
| Weighted F1-score | 0.9237 | 0.9558 |

**Best-performing model: SVM** 

## Testing with New Comments

The trained models can also be used to predict emotions in new text comments that were not part of the original dataset.

Example:

```python
sample_comments = [
    "I am feeling really happy today",
    "I am scared about what might happen",
    "I am extremely angry about this situation"
]
```

The models return a predicted emotion category for each comment.



### Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

## Conclusion

This project demonstrates how Natural Language Processing and machine learning can be combined to classify emotions from text comments.

By comparing Multinomial Naive Bayes and Linear Support Vector Machine models, the project evaluates different approaches to text classification and identifies which model performs better on the given dataset.

The project provides practical experience in text preprocessing, feature extraction, supervised machine learning, model evaluation, and emotion prediction.
