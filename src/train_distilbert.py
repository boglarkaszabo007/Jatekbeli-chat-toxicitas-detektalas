import argparse
import torch
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.metrics import f1_score
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from torch.optim import AdamW

from src.dataset_bert import BertChatDataset


def _prepare_labels(series: pd.Series) -> tuple[pd.Series, int, dict[int, str], dict[str, int]]:
    non_null = series.dropna()
    str_vals = set(non_null.astype(str).str.strip().unique())
    if str_vals.issubset({"O", "E"}):
        cleaned_str = non_null.astype(str).str.strip()
        return cleaned_str, 2, {0: "O", 1: "E"}, {"O": 0, "E": 1}
    numeric = pd.to_numeric(non_null, errors="coerce").dropna().astype(int)
    num_classes = int(max(numeric.max() + 1, 4))
    return numeric, num_classes, {0: "A", 1: "E", 2: "I", 3: "O"}, {"A": 0, "E": 1, "I": 2, "O": 3}


def train_distilbert(
    train_csv: str = "data/train_split.csv",
    val_csv: str = "data/val_split.csv",
    text_col: str = "cleaned_text",
    label_col: str = "intentClass",
    output_dir: str = "models/distilbert_conda",
    epochs: int = 2,
) -> None:
    print(f"Adatok betöltése a DistilBERT modellhez ({train_csv})...")
    train_df = pd.read_csv(train_csv).dropna(subset=[label_col, text_col]).copy()
    val_df = pd.read_csv(val_csv).dropna(subset=[label_col, text_col]).copy()

    train_labels, num_labels, id2label, label2id = _prepare_labels(train_df[label_col])
    val_labels, _, _, _ = _prepare_labels(val_df[label_col])

    train_df = train_df.loc[train_labels.index].copy()
    val_df = val_df.loc[val_labels.index].copy()

    model_name = "distilbert-base-uncased"
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)

    train_dataset = BertChatDataset(train_df[text_col], train_labels, tokenizer, max_len=64)
    val_dataset = BertChatDataset(val_df[text_col], val_labels, tokenizer, max_len=64)

    str_vals = (
        set(train_labels.astype(str).str.strip().unique())
        | set(val_labels.astype(str).str.strip().unique())
    )
    if str_vals.issubset({"O", "E"}) and hasattr(train_dataset, "label_map"):
        inv_map = {v: k for k, v in train_dataset.label_map.items()}
        used_raw_labels = sorted(
            {inv_map[idx] for idx in set(train_dataset.labels) | set(val_dataset.labels) if idx in inv_map}
        )
        ordered_labels = [lbl for lbl in ["O", "E"] if lbl in used_raw_labels] + [
            lbl for lbl in used_raw_labels if lbl not in {"O", "E"}
        ]
        old_to_new = {train_dataset.label_map[lbl]: new_idx for new_idx, lbl in enumerate(ordered_labels)}
        num_labels = len(ordered_labels)
        id2label = {new_idx: lbl for new_idx, lbl in enumerate(ordered_labels)}
        label2id = {lbl: new_idx for new_idx, lbl in enumerate(ordered_labels)}

        train_dataset.labels = [old_to_new[idx] for idx in train_dataset.labels]
        val_dataset.labels = [old_to_new[idx] for idx in val_dataset.labels]

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Készülék a tanításhoz: {device} | Osztályok száma: {num_labels} ({id2label})")

    model = DistilBertForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=2e-5)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if (step + 1) % 200 == 0:
                print(f"  Epoch {epoch+1} | Lépés {step+1}/{len(train_loader)} | Átlag Loss: {total_loss/(step+1):.4f}")

        model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].numpy()

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()

                all_preds.extend(preds)
                all_labels.extend(labels)

        val_f1 = f1_score(all_labels, all_preds, average="macro")
        print(f"Epoch {epoch+1}/{epochs} kész | Train Loss: {total_loss/len(train_loader):.4f} | Val Macro F1: {val_f1:.4f}\n")

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Modell és tokenizer elmentve ide: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", default="data/train_split.csv")
    parser.add_argument("--val-csv", default="data/val_split.csv")
    parser.add_argument("--text-col", default="cleaned_text")
    parser.add_argument("--label-col", default="intentClass")
    parser.add_argument("--output-dir", default="models/distilbert_conda")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    train_distilbert(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        text_col=args.text_col,
        label_col=args.label_col,
        output_dir=args.output_dir,
        epochs=args.epochs,
    )