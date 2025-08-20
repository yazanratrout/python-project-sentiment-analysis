import os
import re
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
import pickle

# Configuration
pad_token = "<pad>"
unk_token = "<unk>"
tokenizer = get_tokenizer("basic_english")
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

def yield_tokens(data_iter):
    for review in data_iter:
        yield tokenizer(review)

def clean_text(text):
    text = text.lower()
    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)
    # Remove punctuation/symbols
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    # Collapse spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_reviews_from_folder(folder_path, label):
    data = []
    for filename in tqdm(os.listdir(folder_path), desc=f"Reading {folder_path}"):
        if filename.endswith(".txt"):
            file_path = os.path.join(folder_path, filename)
            with open(file_path, encoding='utf-8') as f:
                content = f.read().strip()
                data.append((content, label))
    return data

def load_imdb_dataset(base_path):
    train_pos = load_reviews_from_folder(os.path.join(base_path, "train", "pos"), 1)
    train_neg = load_reviews_from_folder(os.path.join(base_path, "train", "neg"), 0)
    test_pos = load_reviews_from_folder(os.path.join(base_path, "test", "pos"), 1)
    test_neg = load_reviews_from_folder(os.path.join(base_path, "test", "neg"), 0)

    print(f"Loaded: {len(train_pos)} train pos, {len(train_neg)} train neg, "
          f"{len(test_pos)} test pos, {len(test_neg)} test neg")

    train_data = train_pos + train_neg
    test_data = test_pos + test_neg

    return train_data, test_data

if __name__ == "__main__":
    imdb_dir = "data/aclImdb"

    # Load raw reviews
    train_data, test_data = load_imdb_dataset(imdb_dir)
    train_df = pd.DataFrame(train_data, columns=["review", "label"])
    test_df = pd.DataFrame(test_data, columns=["review", "label"])

    # Clean text
    train_df["review"] = train_df["review"].apply(clean_text)
    test_df["review"] = test_df["review"].apply(clean_text)

    print("✅ Cleaned text. Example:")
    print(train_df.head())

    # Save initial cleaned train/test
    train_df.to_csv(os.path.join(output_dir, "train_full.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    print("✅ Saved test.csv and full train set as train_full.csv")

    # Split train into train/val 80/20
    train_split, val_split = train_test_split(
        train_df,
        test_size=0.2,
        stratify=train_df["label"],
        random_state=42
    )

    # Save final train/val splits
    train_split.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_split.to_csv(os.path.join(output_dir, "val.csv"), index=False)

    print(f"✅ Split into train ({len(train_split)} samples) and val ({len(val_split)} samples)")

    # Build vocabulary from ONLY train split
    vocab = build_vocab_from_iterator(
        yield_tokens(train_split["review"]),
        specials=[pad_token, unk_token]
    )
    vocab.set_default_index(vocab[unk_token])

    # Save vocabulary and metadata
    with open(os.path.join(output_dir, "vocab.pkl"), "wb") as f:
        pickle.dump(vocab, f)

    with open(os.path.join(output_dir, "vocab_meta.txt"), "w") as f:
        f.write(f"Vocab size: {len(vocab)}\n")
        f.write(f"Pad index: {vocab[pad_token]}\n")
        f.write(f"UNK index: {vocab[unk_token]}\n")

    print(f"✅ Built vocab with {len(vocab)} tokens. Saved to vocab.pkl")
