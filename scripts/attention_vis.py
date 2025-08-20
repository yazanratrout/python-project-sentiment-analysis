import os
import torch
import html
import numpy as np
import pickle
from torchtext.data.utils import get_tokenizer
from dataset import IMDBDataset
from model import BiLSTMClassifier

def visualize_attention(
    model,
    dataset,
    vocab,
    tokenizer,
    num_examples=5,
    device="cpu",
    output_path="outputs/attention_examples.html"
):
    model.eval()
    model.to(device)

    html_snippets = []

    for i in range(num_examples):
        text = dataset.reviews[i]
        label = dataset.labels[i]
        tokens = tokenizer(text)
        token_ids = [vocab[token] for token in tokens]
        input_tensor = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(device)

        with torch.no_grad():
            logits, attn_weights = model(input_tensor)
            pred = torch.round(torch.sigmoid(logits)).item()
            weights = attn_weights.squeeze(0).cpu().numpy()

        # Normalize attention weights
        weights = (weights - weights.min()) / (weights.max() - weights.min() + 1e-6)

        colored_tokens = []
        for token, weight in zip(tokens, weights):
            # red intensity
            color = f"rgba(255, 0, 0, {weight:.2f})"
            safe_token = html.escape(token)
            span = f"<span style='background-color: {color}; padding:2px'>{safe_token}</span>"
            colored_tokens.append(span)

        html_snippets.append(
            f"<p><b>Pred:</b> {int(pred)} | <b>Label:</b> {label}<br>{' '.join(colored_tokens)}</p><hr>\n"
        )

    os.makedirs("outputs", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("<html><body>\n")
        f.writelines(html_snippets)
        f.write("</body></html>")

    print(f"Saved attention visualization to {output_path}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open("outputs/vocab.pkl", "rb") as f:
        vocab = pickle.load(f)

    # Load tokenizer and dataset
    tokenizer = get_tokenizer("basic_english")
    dataset = IMDBDataset("outputs/test.csv", "outputs/vocab.pkl")

    # Load model + embeddings
    embedding_matrix = torch.load("outputs/embedding_matrix.pt")
    model = BiLSTMClassifier(embedding_matrix)
    model.load_state_dict(torch.load("outputs/best_model.pt"))

    # Visualize attention
    visualize_attention(model, dataset, vocab, tokenizer, num_examples=5, device=device)
