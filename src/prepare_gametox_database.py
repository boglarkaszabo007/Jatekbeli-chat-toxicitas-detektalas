from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def resolve_gametox_csv(csv_path: str | Path | None = None) -> Path:
    project_root = Path(__file__).resolve().parent.parent
    candidates = []

    if csv_path is not None:
        p = Path(csv_path)
        candidates.extend([p, Path.cwd() / p, project_root / p])

    candidates.extend([
        project_root / "data" / "gametox_train.csv",
        project_root / "gametox_train.csv",
        Path.cwd() / "data" / "gametox_train.csv",
        Path.cwd() / "gametox_train.csv",
    ])

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Nem található a gametox_train.csv fájl. Keresett helyek:\n  - {searched}")


def map_gametox_label(val: float) -> str:
    return "O" if float(val) == 0.0 else "E"


def prepare_gametox_splits(
    csv_path: str | Path | None = None,
    clean_fn=None,
    drop_train_duplicates: bool = True,
    seed: int = 42,
    save_outputs: bool = False,
    output_dir: str | Path | None = None,
    output_prefix: str = "gametox",
):
    resolved_csv = resolve_gametox_csv(csv_path)
    print(f"[gametox] beolvasás: {resolved_csv}")

    df = pd.read_csv(resolved_csv)
    df = df.dropna(subset=["message", "label"]).copy()
    df["raw_text"] = df["message"].astype(str).str.strip()
    df = df[df["raw_text"] != ""].copy()

    if clean_fn is not None:
        df["cleaned_text"] = df["raw_text"].apply(clean_fn)
    else:
        df["cleaned_text"] = df["raw_text"].str.lower().str.strip()

    df = df[df["cleaned_text"] != ""].copy()
    df["label_4class"] = df["label"].apply(map_gametox_label)
    df["source"] = "gametox"
    df["group_id"] = "gametox_" + df["index"].astype(str)

    # 80% train, 10% val, 10% test rétegzett felosztás fix seed mellett
    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        stratify=df["label_4class"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label_4class"],
        random_state=seed,
    )

    if drop_train_duplicates:
        train_df = train_df.drop_duplicates(subset=["cleaned_text", "label_4class"]).copy()

    cols = ["group_id", "source", "cleaned_text", "label_4class"]
    train_out = train_df[cols].reset_index(drop=True)
    val_out = val_df[cols].reset_index(drop=True)
    test_out = test_df[cols].reset_index(drop=True)

    if save_outputs:
        target_dir = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent.parent / "data"
        target_dir.mkdir(parents=True, exist_ok=True)
        train_out.to_csv(target_dir / f"{output_prefix}_train_split.csv", index=False)
        val_out.to_csv(target_dir / f"{output_prefix}_val_split.csv", index=False)
        test_out.to_csv(target_dir / f"{output_prefix}_test_split.csv", index=False)
        print(f"[gametox] mentve ide: {target_dir}")

    return train_out, val_out, test_out


if __name__ == "__main__":
    gt_train, gt_val, gt_test = prepare_gametox_splits(
        save_outputs=True,
        output_prefix="gametox",
    )
    print("[gametox] splits:", len(gt_train), len(gt_val), len(gt_test))
    print("[gametox] train label counts:\n", gt_train["label_4class"].value_counts())
    print("[gametox] source column values:", gt_train["source"].unique())