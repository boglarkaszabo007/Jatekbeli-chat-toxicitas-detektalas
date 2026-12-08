from pathlib import Path
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.metrics import f1_score

from src.dataset import ChatDataset
from src.model import ChatBiLSTM

LABEL_TO_IDX_2CLASS = {"O": 0, "E": 1}


def _prepare_labels(series: pd.Series) -> tuple[pd.Series, int, dict[int, str]]:
    non_null = series.dropna()
    str_vals = set(non_null.astype(str).str.strip().unique())
    if str_vals.issubset({"O", "E"}):
        cleaned_str = non_null.astype(str).str.strip()
        return cleaned_str, 2, {0: "O", 1: "E"}
    numeric = pd.to_numeric(non_null, errors="coerce").dropna().astype(int)
    num_classes = int(max(numeric.max() + 1, 4))
    return numeric, num_classes, {0: "A", 1: "E", 2: "I", 3: "O"}


def train_model(
    train_csv: str = "data/train_split.csv",
    val_csv: str = "data/val_split.csv",
    text_col: str = "cleaned_text",
    label_col: str = "intentClass",
    output_path: str = "models/bilstm_conda.pt",
    vocab_path: str | None = None,
    epochs: int = 5,
) -> None:
    print(f"Adatok betöltése a BiLSTM modellhez ({train_csv})...")
    train_df = pd.read_csv(train_csv).dropna(subset=[label_col, text_col]).copy()
    val_df = pd.read_csv(val_csv).dropna(subset=[label_col, text_col]).copy()

    train_labels, num_classes, id2label = _prepare_labels(train_df[label_col])
    val_labels, _, _ = _prepare_labels(val_df[label_col])

    train_df = train_df.loc[train_labels.index].copy()
    val_df = val_df.loc[val_labels.index].copy()

    train_dataset = ChatDataset(train_df[text_col], train_labels, max_len=50)
    val_dataset = ChatDataset(val_df[text_col], val_labels, vocab=train_dataset.vocab, max_len=50)

    str_vals = (
        set(train_labels.astype(str).str.strip().unique())
        | set(val_labels.astype(str).str.strip().unique())
    )
    if str_vals.issubset({"O", "E"}):
        inv_map = {v: k for k, v in train_dataset.label_map.items()}
        used_raw_labels = sorted(
            {inv_map[idx] for idx in set(train_dataset.labels) | set(val_dataset.labels) if idx in inv_map}
        )
        ordered_labels = [lbl for lbl in ["O", "E"] if lbl in used_raw_labels] + [
            lbl for lbl in used_raw_labels if lbl not in {"O", "E"}
        ]
        old_to_new = {train_dataset.label_map[lbl]: new_idx for new_idx, lbl in enumerate(ordered_labels)}
        num_classes = len(ordered_labels)
        id2label = {new_idx: lbl for new_idx, lbl in enumerate(ordered_labels)}

        train_dataset.labels = [old_to_new[idx] for idx in train_dataset.labels]
        val_dataset.labels = [old_to_new[idx] for idx in val_dataset.labels]

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    vocab_size = len(train_dataset.vocab)
    embedding_dim = 128
    hidden_dim = 64
    n_layers = 2
    max_len = 50

    model = ChatBiLSTM(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        output_dim=num_classes,
        n_layers=n_layers,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Készülék a tanításhoz: {device} | Osztályok száma: {num_classes} ({id2label})")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for texts, labels in train_loader:
            texts, labels = texts.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(texts)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for texts, labels in val_loader:
                texts = texts.to(device)
                outputs = model(texts)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()

                all_preds.extend(preds)
                all_labels.extend(labels.numpy())

        val_f1 = f1_score(all_labels, all_preds, average="macro")
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {total_loss/len(train_loader):.4f} | Val Macro F1: {val_f1:.4f}")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    raw_vocab = train_dataset.vocab
    if hasattr(raw_vocab, "get_stoi"):
        stoi = dict(raw_vocab.get_stoi())
    elif isinstance(raw_vocab, dict):
        stoi = dict(raw_vocab)
    else:
        stoi = {token: idx for idx, token in enumerate(raw_vocab)}

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "vocab": stoi,
        "id2label": id2label,
        "config": {
            "vocab_size": vocab_size,
            "embedding_dim": embedding_dim,
            "hidden_dim": hidden_dim,
            "output_dim": num_classes,
            "n_layers": n_layers,
            "max_len": max_len,
        },
    }
    torch.save(checkpoint, out_file)

    resolved_vocab_path = Path(vocab_path) if vocab_path else out_file.with_name(f"{out_file.stem}_vocab.json")
    resolved_vocab_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_vocab_path.write_text(json.dumps(stoi, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nBiLSTM modell elmentve: {out_file}")
    print(f"Szótár elmentve: {resolved_vocab_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", default="data/train_split.csv")
    parser.add_argument("--val-csv", default="data/val_split.csv")
    parser.add_argument("--text-col", default="cleaned_text")
    parser.add_argument("--label-col", default="intentClass")
    parser.add_argument("--output-path", default="models/bilstm_conda.pt")
    parser.add_argument("--vocab-path", default=None)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    train_model(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        text_col=args.text_col,
        label_col=args.label_col,
        output_path=args.output_path,
        vocab_path=args.vocab_path,
        epochs=args.epochs,
    )