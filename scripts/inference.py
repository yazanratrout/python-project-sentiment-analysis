import re
import torch
import pickle
from torch.nn.functional import sigmoid
from torchtext.data.utils import get_tokenizer
from model import BiLSTMClassifier

def load_vocab(vocab_path="outputs/vocab.pkl"):
    with open(vocab_path, "rb") as f:
        return pickle.load(f)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def predict_review(
    text,
    model,
    vocab,
    tokenizer,
    device="cpu"
):
    model.eval()
    model.to(device)

    cleaned = clean_text(text)
    tokens = tokenizer(cleaned)
    token_ids = [vocab[token] for token in tokens]
    input_tensor = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(device)

    with torch.no_grad():
        logits, attn_weights = model(input_tensor)
        prob = sigmoid(logits).item()
        pred = int(round(prob))

    return pred, prob, tokens, attn_weights.squeeze(0).cpu().tolist()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = get_tokenizer("basic_english")
    vocab = load_vocab("outputs/vocab.pkl")
    # Load model
    embedding_matrix = torch.load("outputs/embedding_matrix.pt")
    model = BiLSTMClassifier(embedding_matrix)
    model.load_state_dict(torch.load("outputs/best_model.pt"))
    # Usage
    text = input("Enter a movie review: ")
    label, confidence, tokens, attn_weights = predict_review(text, model, vocab, tokenizer, device)
    print(f"\nPrediction: {'Positive' if label == 1 else 'Negative'} (Confidence: {confidence:.4f})")
    print("Attention:")
    for token, weight in zip(tokens, attn_weights):
        print(f"  {token:15s}  →  weight: {weight:.4f}")
