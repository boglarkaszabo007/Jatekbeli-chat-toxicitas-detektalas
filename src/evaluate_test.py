import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

from src.dataset_bert import BertChatDataset


def evaluate_on_test():
    model_dir = "models/distilbert_conda"
    test_df = pd.read_csv("data/test_split.csv").dropna(
        subset=["intentClass", "cleaned_text"]
    )

    tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
    model = DistilBertForSequenceClassification.from_pretrained(model_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    test_dataset = BertChatDataset(
        test_df["cleaned_text"], test_df["intentClass"], tokenizer, max_len=64
    )
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    inv_label_map = {0: "A", 1: "E", 2: "I", 3: "O"}
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].numpy()

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels)

    pred_labels = [inv_label_map[p] for p in all_preds]
    true_labels = [inv_label_map[t] for t in all_labels]

    print("--- VÉGSŐ TESZT EREDMÉNYEK (DistilBERT) ---")
    print(classification_report(true_labels, pred_labels, digits=4))
    test_macro_f1 = f1_score(true_labels, pred_labels, average="macro")
    print(f"Test Macro F1: {test_macro_f1:.4f}")

    # Néhány téves predikció kiírása hibaelemzéshez
    errors = test_df.iloc[: len(true_labels)].copy()
    errors["true_class"] = true_labels
    errors["pred_class"] = pred_labels
    mismatches = errors[errors["true_class"] != errors["pred_class"]]

    print("\n--- MINTA TÉVES OSZTÁLYOZÁSOK (első 10) ---")
    print(
        mismatches[["cleaned_text", "true_class", "pred_class"]]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    evaluate_on_test()