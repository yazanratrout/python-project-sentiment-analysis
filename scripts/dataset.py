import torch
from torch.utils.data import Dataset
import pandas as pd
from torchtext.data.utils import get_tokenizer
import pickle

class IMDBDataset(Dataset):
    def __init__(self, csv_path, vocab_path):
        # Load data
        self.df = pd.read_csv(csv_path)
        self.reviews = self.df["review"].tolist()
        self.labels = self.df["label"].tolist()

        # Load vocab
        with open(vocab_path, "rb") as f:
            self.vocab = pickle.load(f)

        self.tokenizer = get_tokenizer("basic_english")

    def __len__(self):
        return len(self.reviews)

    def __getitem__(self, idx):
        review = self.reviews[idx]
        label = self.labels[idx]

        # Tokenize and numericalize
        tokens = self.tokenizer(review)
        token_ids = [self.vocab[token] for token in tokens]

        return torch.tensor(token_ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)
