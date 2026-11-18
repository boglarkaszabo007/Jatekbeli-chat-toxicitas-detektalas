import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.metrics import f1_score

from src.dataset import ChatDataset
from src.model import ChatBiLSTM

def train_model():
    print("Adatok betöltése a BiLSTM modellhez...")
    train_df = pd.read_csv("data/train_split.csv").dropna(subset=['intentClass', 'cleaned_text'])
    val_df = pd.read_csv("data/val_split.csv").dropna(subset=['intentClass', 'cleaned_text'])

    # 1. Dataset és DataLoader létrehozása
    train_dataset = ChatDataset(train_df['cleaned_text'], train_df['intentClass'], max_len=50)
    # A validációs halmaz a train szótárát (vocab) használja!
    val_dataset = ChatDataset(val_df['cleaned_text'], val_df['intentClass'], vocab=train_dataset.vocab, max_len=50)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    # 2. Modell,veszteségfüggvény és optimalizáló inicializálása
    vocab_size = len(train_dataset.vocab)
    model = ChatBiLSTM(vocab_size=vocab_size, embedding_dim=128, hidden_dim=64, output_dim=4, n_layers=2)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Készülék a tanításhoz: {device}")

    # 3. Tanítási ciklus (Epochs)
    epochs = 5
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for texts, labels in train_loader:
            texts, labels = texts.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(texts)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()

        # 4. Validációs értékelés minden epoch végén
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

        val_f1 = f1_score(all_labels, all_preds, average='macro')
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {total_loss/len(train_loader):.4f} | Val Macro F1: {val_f1:.4f}")

    print("\nA BiLSTM tanítás sikeresen lefutott!")

if __name__ == "__main__":
    train_model()