# CONDA játékbeli chat-toxicitás detektálás

Mélytanulási féléves projekt a **CONDA** (Dota 2 játékbeli chat) adathalmazon négy osztály (`A`, `E`, `I`, `O`) megkülönböztetésére. A cél a klasszikus baseline (**TF-IDF + Logisztikus regresszió**) túlteljesítése neurális hálózatokkal (**BiLSTM** és finomhangolt **DistilBERT**), adatszivárgás-mentes (`matchId`-alapú) felosztás mellett.

---

## Osztályok

* **`A` (Action):** Játékon belüli akcióra/tevékenységre vonatkozó üzenetek.
* **`E` (Explicit):** Közvetlen, nyíltan toxikus vagy durva megnyilvánulások.
* **`I` (Implicit):** Burkolt, gúnyos vagy közvetett toxikus üzenetek.
* **`O` (Others):** Nem toxikus, általános játékbeli üzenetek és megjegyzések.

---

## Adatelőkészítés és `matchId`-alapú szétválasztás

* A nyers CONDA CSV adatok (`CONDA_train.csv`, `CONDA_valid.csv`, `CONDA_test.csv`) tisztításra kerültek (`cleaned_text`, hiányzó `intentClass` és szövegértékek szűrése).
* A felosztás **`matchId` szinten** történik (`data/train_split.csv`, `data/val_split.csv`, `data/test_split.csv`), így ugyanazon mérkőzés üzenetei nem kerülnek szét a tanító-, validációs és teszthalmazok között. Ez megelőzi az adatszivárgást, és valós képet ad az új mérkőzésekre való általánosításról.

---

## Modellek és eredmények

A futtatások **PyTorch** és **Hugging Face `transformers`** (`distilbert-base-uncased`) környezetben, **Windows CPU-n** készültek.

### Összehasonlító táblázat (Macro F1)

| Modell | Megközelítés | Validációs Macro F1 | Teszt Macro F1 |
| :--- | :--- | :---: | :---: |
| **Baseline** | TF-IDF + Logisztikus regresszió | `0.8033` | — |
| **BiLSTM** | PyTorch kétirányú LSTM (5 epoch) | `0.8248` | — |
| **DistilBERT** | `distilbert-base-uncased` finomhangolás (`lr=2e-5`, `batch_size=32`, `max_len=64`, 2 epoch) | `0.8466` *(mentett futás)* / `0.8575` *(korábbi futás)* | **`0.8375`** |

### Végső teszteredmények (`data/test_split.csv`, 5 259 minta)

* **Test Macro F1:** `0.8375`
* **Accuracy:** `0.9135`
* **Macro avg:** Precision `0.8413`, Recall `0.8349`, F1 `0.8375`

| Osztály | Precision | Recall | F1-score | Support |
| :---: | :---: | :---: | :---: | :---: |
| **A** | `0.7260` | `0.7744` | `0.7494` | 390 |
| **E** | `0.8832` | `0.8760` | `0.8796` | 742 |
| **I** | `0.8082` | `0.7398` | `0.7725` | 319 |
| **O** | `0.9478` | `0.9496` | `0.9487` | 3808 |

---

## Hibaelemzés – főbb mintázatok

* **Kulcsszó-alapú tévesztések (`O` -> `E`):** Nem toxikus üzenetek is kaphatnak `E` predikciót, ha erős vagy trágár szavak szerepelnek bennük (pl. játékértékelés közben).
* **Rövid üzenetek és hiányzó meccskontextus (`A` / `O`):** Számok vagy rövid játékhívások önmagukban többértelműek a környező üzenetek és a meccsállapot ismerete nélkül.
* **Implicit toxicitás (`I` vs. `O` / `E`):** A szarkazmus, gúny és burkolt utalások nehezebben elkülöníthetők a sima megjegyzésektől vagy a közvetlen sértésektől.

---

## Telepítés és futattás

* Ezeket a terminálba kell írni.
* 1.Függőségek telepítése
*    pip install torch transformers pandas scikit-learn

* 2.DistilBERT finomhangolása és mentése (models/distilbert_conda):
*    python -m src.train_distilbert

* 3.Kiértékelés a teszthalmazon:
*    python -m src.evaluate_test

---

## Projektstruktúra

```text
├── .gitignore
├── AI_USAGE.md
├── README.md
├── requirements.txt
├── data/
│   ├── CONDA_test.csv
│   ├── CONDA_train.csv
│   ├── CONDA_valid.csv
│   ├── test_split.csv
│   ├── train_split.csv
│   └── val_split.csv
├── models/                  # .gitignore-ban kizárva (mentett súlyok)
│   └── distilbert_conda/
│       ├── config.json
│       ├── model.safetensors
│       ├── tokenizer_config.json
│       └── tokenizer.json
├── notebooks/
└── src/
    ├── __pycache__/              # .gitignore-ban kizárva
    │   ├── baseline.cpython-314.pyc
    │   ├── data.cpython-314.pyc
    │   ├── dataset.cpython-314.pyc
    │   ├── dataset_bert.cpython-314.pyc
    │   ├── evaluate_test.cpython-314.pyc
    │   ├── model.cpython-314.pyc
    │   ├── teszt.cpython-314.pyc
    │   ├── train_distilbert.cpython-314.pyc
    │   └── train_lstm.cpython-314.pyc
    ├── baseline.py
    ├── data.py
    ├── dataset.py
    ├── dataset_bert.py
    ├── evaluate_test.py
    ├── model.py
    ├── teszt.py
    ├── train_distilbert.py
    └── train_lstm.py