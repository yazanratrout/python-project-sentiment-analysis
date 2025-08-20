# IMDB Sentiment Analysis with BiLSTM + Attention

This project implements a deep learning model that classifies movie reviews from the IMDB dataset as **positive** or **negative**. It uses a **BiLSTM neural network with attention**, enhanced by **pretrained GloVe word embeddings**.

---

## Project Overview

- Dataset: [IMDB movie reviews](https://ai.stanford.edu/~amaas/data/sentiment/)
- Model: BiLSTM with attention mechanism
- Embeddings: GloVe (`glove.6B.300d`)
- Metrics: Accuracy, Precision, Recall, F1-score, ROC AUC
- Framework: PyTorch

---

## Features

- Cleaned and tokenized IMDB reviews
- Pretrained GloVe word vectors for meaningful embeddings
- BiLSTM with self-attention for better sequence understanding
- Visualized attention, ROC, confusion matrix
- Real-time sentiment prediction on custom reviews
- Saved training curves and evaluation reports

---

## Quick Start

### 1. Install Dependencies
pip install -r requirements.txt

### 2. Preprocess the Data
python scripts/preprocess.py

### 3. Build GloVe Embedding Matrix
python scripts/build_embeddings.py

### 4. Train the Model
python scripts/train.py

### 5. Evaluate the Model
python scripts/evaluate.py

### 6. Visualize Attention (Optional)
python scripts/attention_vis.py

### 7. Predict Your Own Review
python scripts/inference.py