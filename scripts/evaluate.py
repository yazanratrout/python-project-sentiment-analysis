import os
import torch
from torch.nn.functional import sigmoid
from model import BiLSTMClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from loaders import get_imdb_loaders

def evaluate_model(model, test_loader, device="cpu"):
    model.eval()
    model.to(device)

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            logits, _ = model(x_batch)
            probs = sigmoid(logits)
            preds = torch.round(probs)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y_batch.cpu().tolist())

    return all_preds, all_labels


if __name__ == "__main__":
    # Load embedding + model
    embedding_matrix = torch.load("outputs/embedding_matrix.pt")
    model = BiLSTMClassifier(embedding_matrix)
    model.load_state_dict(torch.load("outputs/best_model.pt"))
    # Load test data
    _, _, test_loader = get_imdb_loaders(batch_size=32)
    # Evaluate
    device = "cuda" if torch.cuda.is_available() else "cpu"
    preds, labels = evaluate_model(model, test_loader, device)
    # Compute accuracy
    correct = sum([p == y for p, y in zip(preds, labels)])
    total = len(labels)
    accuracy = correct / total
    print(f"✅ Test Accuracy: {accuracy:.4f}")

    # Generate classification report and confusion matrix
    report = classification_report(labels, preds, target_names=["Negative", "Positive"], digits=4)
    cm = confusion_matrix(labels, preds)

    print("\n📊 Classification Report:")
    print(report)
    print("Confusion Matrix:")
    print(cm)
    # Save results to file
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "classification_report.txt"), "w") as f:
        f.write("Classification Report\n")
        f.write("=====================\n")
        f.write(report + "\n\n")
        f.write("Confusion Matrix\n")
        f.write("================\n")
        for row in cm:
            f.write(" ".join(map(str, row)) + "\n")

    print(f"Saved report to {output_dir}/classification_report.txt")

    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
    plt.close()
    print("Saved confusion matrix plot to confusion_matrix.png")

    # Plot ROC Curve
    # Use raw probabilities (not rounded predictions)
    # these are already sigmoid values if they are not saved yet
    probs = sigmoid(torch.tensor(preds))
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.4f})", color="darkorange")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC)")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "roc_curve.png"))
    plt.close()
    print("Saved ROC curve plot to roc_curve.png")