import os
import torch
import torch.nn as nn
from torch.nn.functional import sigmoid
from plot_utils import plot_learning_curves
import torch.optim as optim
from model import BiLSTMClassifier
from loaders import get_imdb_loaders

def binary_accuracy(preds, labels):
    rounded = torch.round(sigmoid(preds))
    correct = (rounded == labels).float()
    return correct.sum() / len(correct)

def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    optimizer,
    num_epochs=10,
    device="cpu",
    save_path="outputs/best_model.pt"
):
    model.to(device)
    loss_fn = nn.BCEWithLogitsLoss()

    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    best_val_acc = 0.0
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        train_loss, train_acc = 0, 0

        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            logits, _ = model(x_batch)
            loss = loss_fn(logits, y_batch.float())
            acc = binary_accuracy(logits, y_batch)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_acc += acc.item()

        # Validation
        model.eval()
        val_loss, val_acc = 0, 0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                logits, _ = model(x_batch)
                loss = loss_fn(logits, y_batch.float())
                acc = binary_accuracy(logits, y_batch)

                val_loss += loss.item()
                val_acc += acc.item()

        # Epoch results
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        avg_train_acc = train_acc / len(train_loader)
        avg_val_acc = val_acc / len(val_loader)

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accuracies.append(avg_train_acc)
        val_accuracies.append(avg_val_acc)

        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Train Loss: {avg_train_loss:.4f}, Acc: {avg_train_acc:.4f} | "
              f"Val Loss: {avg_val_loss:.4f}, Acc: {avg_val_acc:.4f}")

        # Save best model
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            torch.save(model.state_dict(), save_path)
            print(f"Saved new best model (Val Acc: {best_val_acc:.4f}) to {save_path}")

    plot_learning_curves(
    train_losses, val_losses,
    train_accuracies, val_accuracies,
    save_path="outputs/learning_curves.png"
    )

    return train_losses, val_losses, train_accuracies, val_accuracies

if __name__ == "__main__":
    # Load pretrained embedding matrix
    embedding_matrix = torch.load("outputs/embedding_matrix.pt")
    # Get DataLoaders
    train_loader, val_loader, _ = get_imdb_loaders(batch_size=32)
    # Initialize model
    model = BiLSTMClassifier(embedding_matrix)
    # Choose optimizer
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    # Train the model
    train_model(
        model,
        train_loader,
        val_loader,
        optimizer,
        num_epochs=5,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )