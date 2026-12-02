import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.metrics import f1_score
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from torch.optim import AdamW

from src.dataset_bert import BertChatDataset

def train_distilbert():
    print("Adatok betöltése a DistilBERT modellhez...")
    train_df = pd.read_csv("data/train_split.csv").dropna(subset=['intentClass', 'cleaned_text'])
    val_df = pd.read_csv("data/val_split.csv").dropna(subset=['intentClass', 'cleaned_text'])

    model_name = "distilbert-base-uncased"
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)

    train_dataset = BertChatDataset(train_df['cleaned_text'], train_df['intentClass'], tokenizer, max_len=64)
    val_dataset = BertChatDataset(val_df['cleaned_text'], val_df['intentClass'], tokenizer, max_len=64)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Készülék a tanításhoz: {device}")

    model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=4)
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=2e-5)

    epochs = 2
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for step, batch in enumerate(train_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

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
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label'].numpy()

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()

                all_preds.extend(preds)
                all_labels.extend(labels)

        val_f1 = f1_score(all_labels, all_preds, average='macro')
        print(f"Epoch {epoch+1}/{epochs} kész | Train Loss: {total_loss/len(train_loader):.4f} | Val Macro F1: {val_f1:.4f}\n")

    output_dir = "models/distilbert_conda"
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Modell és tokenizer elmentve ide: {output_dir}")

if __name__ == "__main__":
    train_distilbert()

