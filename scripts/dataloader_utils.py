import torch
from torch.nn.utils.rnn import pad_sequence
import pickle

def get_collate_fn(vocab_path):
    # Load vocab to get pad token index
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    pad_idx = vocab["<pad>"]

    def collate_fn(batch):
        token_seqs, labels = zip(*batch)
        padded_seqs = pad_sequence(token_seqs, batch_first=True, padding_value=pad_idx)
        labels = torch.stack(labels)
        return padded_seqs, labels

    return collate_fn
