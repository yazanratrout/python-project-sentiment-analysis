import os
from torch.utils.data import DataLoader
from dataset import IMDBDataset
from dataloader_utils import get_collate_fn

def get_imdb_loaders(data_dir="outputs", vocab_path="outputs/vocab.pkl", batch_size=32):
    # Datasets
    train_dataset = IMDBDataset(os.path.join(data_dir, "train.csv"), vocab_path)
    val_dataset   = IMDBDataset(os.path.join(data_dir, "val.csv"), vocab_path)
    test_dataset  = IMDBDataset(os.path.join(data_dir, "test.csv"), vocab_path)

    # Collate function (for padding)
    collate_fn = get_collate_fn(vocab_path)

    # Loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader, test_loader
