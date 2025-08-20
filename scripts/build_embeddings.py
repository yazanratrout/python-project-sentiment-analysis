import os
import torch
import pickle
import numpy as np

# Configuration
glove_path = "embeddings/glove.6B.300d.txt"
vocab_path = "outputs/vocab.pkl"
save_path = "outputs/embedding_matrix.pt"
embedding_dim = 300

# Load vocabulary
with open(vocab_path, "rb") as f:
    vocab = pickle.load(f)

vocab_words = set(vocab.get_stoi().keys())
vocab_size = len(vocab)

# Initialize random embedding matrix
embedding_matrix = np.random.normal(0, 0.1, size=(vocab_size, embedding_dim)).astype(np.float32)

# Read GloVe and insert matching vectors
print(f"Loading GloVe from {glove_path} ...")
found = 0

with open(glove_path, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) != embedding_dim + 1:
            continue
        word = parts[0]
        if word in vocab_words:
            try:
                vector = np.array(parts[1:], dtype=np.float32)
                idx = vocab[word]
                embedding_matrix[idx] = vector
                found += 1
            except ValueError:
                continue

print(f"✅ Loaded {found} vectors from GloVe matching vocab words.")
print(f"ℹMissing embeddings filled with random noise.")

# Convert to torch tensor and save
embedding_tensor = torch.from_numpy(embedding_matrix)
torch.save(embedding_tensor, save_path)

print(f"✅ Embedding matrix saved to {save_path}")
print(f"Shape: {embedding_tensor.shape}  (vocab_size × embedding_dim)")
