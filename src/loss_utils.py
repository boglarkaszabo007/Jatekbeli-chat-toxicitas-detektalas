from pathlib import Path
import pandas as pd
import torch
from loss_utils import get_weighted_criterion

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CLASS_NAMES = ["O", "A", "E", "I"]
LABEL2ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID2LABEL = {idx: name for idx, name in enumerate(CLASS_NAMES)}


def load_combined_train_df(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    conda_train = pd.read_csv(data_dir / "train_split.csv")
    gametox_train = pd.read_csv(data_dir / "gametox_train_split.csv")

    # Biztonsági oszlop-ellenőrzés és egységesítés
    for name, df in [("conda_train", conda_train), ("gametox_train", gametox_train)]:
        missing = {"cleaned_text", "label_4class"} - set(df.columns)
        if missing:
            raise ValueError(f"{name} hiányzó oszlopai: {missing}")

    if "source" not in conda_train.columns:
        conda_train = conda_train.copy()
        conda_train["source"] = "conda"

    combined = pd.concat(
        [
            conda_train[["cleaned_text", "label_4class", "source"]],
            gametox_train[["cleaned_text", "label_4class", "source"]],
        ],
        ignore_index=True,
    )
    combined = combined[combined["label_4class"].isin(CLASS_NAMES)].copy()
    combined["label_id"] = combined["label_4class"].map(LABEL2ID)
    return combined.reset_index(drop=True)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_df = load_combined_train_df()

    print("Összevont train méret:", len(train_df))
    print("Osztályeloszlás:\n", train_df["label_4class"].value_counts())

    criterion, weights = get_weighted_criterion(
        train_labels=train_df["label_4class"],
        class_names=CLASS_NAMES,
        power=0.5,       # 0.0 = súlyozatlan, 0.5 = csillapított, 1.0 = erősebb kiegyenlítés
        max_weight=5.0,  # plafon a nagyon ritka osztályok ellen
        device=device,
    )

    print("Kiszámolt osztálysúlyok:", {k: round(v, 4) for k, v in zip(CLASS_NAMES, weights.tolist())})