# Toxikus chat detektálás és valós idejű moderációs asszisztens

Két angol nyelvű online játékos chat-adathalmazon (**CONDA – Dota 2** és **GameTox – World of Tanks**) betanított mélytanulási osztályozókat (**ChatBiLSTM** és **DistilBERT**) és egy helyben futó, `tkinter` alapú asztali moderációs és átfogalmazó alkalmazást (`src/app.py`) összefogó projekt[cite: 7, 8, 9].

---

## Projekt áttekintés

A rendszer feladata, hogy a játékbeli chatüzeneteket szándék és toxicitás szerint osztályozza, megjelenítse az osztályokhoz tartozó Softmax-valószínűségeket, és a nyíltan toxikus (`E`) vagy szarkasztikus (`I`) üzenetekhez kulturáltabb, játékhelyzethez illő átfogalmazási javaslatot adjon[cite: 7, 8]:

* **Osztályok és címkekiosztás:**
  * **CONDA (4 osztály):** `O` (ártalmatlan / semleges), `A` (akcióhívás), `E` (nyílt toxicitás), `I` (szarkazmus) — indexelés: `0: A, 1: E, 2: I, 3: O`.
  * **GameTox (2 osztály):** `O` (ártalmatlan / semleges), `E` (nyílt toxicitás) — indexelés: `0: O, 1: E`.
* **Kétlépcsős moderációs folyamat:**
  1. **Neurális osztályozás:** Mind a négy betanított modell angol nyelvű játékos chat-adathalmazokon tanult, és az üzenet besorolása mellett a teljes valószínűségi eloszlást (valamint határhelyzet-figyelmeztetést) is visszaadja.
  2. **Szabályalapú utónyelvi átfogalmazás (`rephrase_message`):** Nem gépi tanulással, hanem előre megírt reguláris kifejezésekkel, szótáras cserékkel és biztonsági tartalék sablonokkal semlegesíti a trágár vagy támadó kifejezéseket (pl. `fuck you` → `I disagree with that call`, `motherfucker` → `Frustrating play`), így a javaslatban nem marad nyers káromkodás. A felület tartalmaz egy előre definiált magyar szabálylistát is a magyar nyelvű GUI-teszteléshez.

---

## Projekt struktúra

```text
Projekt VSC-ben/
├── data/
│   ├── CONDA_test.csv
│   ├── CONDA_train.csv
│   ├── CONDA_valid.csv
│   ├── gametox_train.csv
│   ├── gametox_test_split.csv
│   ├── gametox_train_split.csv
│   ├── gametox_val_split.csv
│   ├── test_split.csv
│   ├── train_split.csv
│   └── val_split.csv
├── models/
│   ├── bilstm_conda.pt + bilstm_conda_vocab.json
│   ├── bilstm_gametox.pt + bilstm_gametox_vocab.json
│   ├── distilbert_conda/
│   └── distilbert_gametox/
├── notebooks/
├── src/
│   ├── app.py
│   ├── baseline.py
│   ├── data.py
│   ├── dataset_bert.py
│   ├── dataset.py
│   ├── evaluate_test.py
│   ├── loss_utils.py
│   ├── model.py
│   ├── prepare_gametox_database.py
│   ├── teszt.py
│   ├── train_distilbert.py
│   └── train_lstm.py
├── .gitignore
├── AI_USAGE.md
├── README.md
└── requirements.txt
```[cite: 7, 9]

---

## Adathalmazok összehasonlítása

| Szempont | CONDA | GameTox |
| :--- | :--- | :--- |
| **Forrásjáték és nyelv** | Dota 2 (MOBA csapatjáték) — angol | World of Tanks (taktikai harckocsis játék) — angol |
| **Előkészítés és felosztás** | `matchId`-alapú felosztás (`train/val/test_split.csv`) | `src/prepare_gametox_database.py` — rétegzett 80/10/10 split + duplikátumszűrés a tanítóhalmazon |
| **Osztályok és indexelés** | 4 osztály (`0: A, 1: E, 2: I, 3: O`) | 2 osztály (`0: O, 1: E`) |
| **Mintaszámok** | Teszthalmaz: 5 259 minta (3 808 O, 742 E, 390 A, 319 I) | Összesen 31 330 minta (Train: 22 738, Val: 4 296, Test: 4 296) |
| **Osztályeloszlás** | Kiegyensúlyozatlan 4 osztályos eloszlás | Kiegyensúlyozatlan bináris (Train: O 75,53% / 17 173, E 24,47% / 5 565) |
| **Szöveges sajátosságok** | Dota 2 szleng, pályahívások, rövidítések, `[SEPA]` szeparátorok | World of Tanks közösségi szleng, rövid meccsbeli beszólások és kontextusfüggő sértések |[cite: 7, 9]

---

## Modellarchitektúrák

* **Saját `ChatBiLSTM` (`src/model.py`):** Elölről (from scratch) tanított, kétirányú, kétrétegű LSTM hálózat (`embedding_dim = 128`, `hidden_dim = 64`, `n_layers = 2`, `dropout = 0.3`, zárt szószótár `max_len = 50`, `<UNK>` token az ismeretlen szavakra). Rendkívül kis méretű és azonnali CPU-inferenciát biztosít, ugyanakkor a zárt szótár miatt a ritkább vagy egybeírt összetett alakoknál bizonytalanabb lehet.
* **Finomhangolt `DistilBERT` (`distilbert-base-uncased`):** Előtanított, 6 rétegű transzformer enkóder többfejű önfigyelmi (`Multi-Head Self-Attention`) mechanizmussal és WordPiece részszavas (`subword`) tokenizálással (`max_len = 64`). A subword bontásnak köszönhetően az összetett sértéseknél (pl. `motherfucker`, `dickhead`, `fucker`) és vegyes üzeneteknél (pl. `go mid fucker`) is nagy magabiztossággal felismeri a toxicitást[cite: 7, 9].

---

## Betanított modellek és validációs eredmények

| Modell | Adathalmaz | Beállítások | Végső Val Macro F1 |
| :--- | :--- | :--- | :--- |
| `bilstm_conda.pt` | CONDA (Dota 2, 4 osztály) | 5 epoch, Adam (`lr=0.001`), `batch_size=64` | **0.8311** (Train Loss: `0.3002`) |
| `distilbert_conda` | CONDA (Dota 2, 4 osztály) | 2 epoch, AdamW (`lr=2e-5`), `batch_size=32` | **0.8466** |
| `bilstm_gametox.pt` | GameTox (World of Tanks, 2 osztály) | 5 epoch, Adam (`lr=0.001`), `batch_size=64` | **0.8276** (Train Loss: `0.2951`) |
| `distilbert_gametox` | GameTox (World of Tanks, 2 osztály) | 2 epoch, AdamW (`lr=2e-5`), `batch_size=32` | **0.8577** (Train Loss: `0.2507`) |[cite: 7, 8]

---

## Élő GUI-teszteredmények összehasonlítása

| Tesztüzenet | BiLSTM CONDA (4 oszt.) | DistilBERT CONDA (4 oszt.) | BiLSTM GameTox (2 oszt.) | DistilBERT GameTox (2 oszt.) |
| :--- | :--- | :--- | :--- | :--- |
| `hi` / `omg` | `O` (99.4%) | `O` (99.5%–99.6%) | `O` (99.0% / 98.9%) | `O` (99.2%–98.6%) |
| `go mid` / `go top` / `behind you` | `O` (96.7–97.6%) | `O` (93.8%) | `O` (99.2%) | `O` (98.1%) |
| `fuck` / `fucking shit` | `E` (98.9%) | `E` (95.9%) | `E` (96.2% / 97.8%) | `E` (92.4%) |
| `motherfucker` | `O` (60.2%) `[E: 35.2%]` | `E` (97.4%) | `E` (51.5%) `[O: 48.5%]` | `E` (94.7%) |
| `fucker` | `E` (92.3%) | `E` (94.2%) | `E` (52.7%) `[O: 47.3%]` | `E` (94.9%) |
| `dickhead` | `O` (89.9%) | `E` (94.0%) | `E` (83.1%) | `E` (94.6%) |
| `dick` | `E` (96.8%) | `E` (94.1%) | `O` (92.0%) | `E` (86.3%) |
| `cunt` / `pussy` | `E` (95.0%) / `E` (92.6%) | `E` (96.9%) / `E` (96.1%) | `E` (89.9% / 83.9%) | `E` (94.7%) |
| `go mid fucker` | `E` (74.2%) | `E` (93.5%) | `O` (80.6%) `[E: 19.4%]` | `E` (94.5%) |
| `go mid fuck` | `E` (91.5%) | `E` (83.0%) | `E` (96.7%) | `E` (93.2%) |
```[cite: 9]

---

## Használat (PowerShell)

### 1. GameTox adathalmaz előkészítése
```powershell
python -m src.prepare_gametox_database

# BiLSTM — GameTox (2 osztály)
python -m src.train_lstm --train-csv data/gametox_train_split.csv --val-csv data/gametox_val_split.csv --text-col cleaned_text --label-col label_4class --output-path models/bilstm_gametox.pt

# DistilBERT — GameTox (2 osztály)
python -m src.train_distilbert --train-csv data/gametox_train_split.csv --val-csv data/gametox_val_split.csv --text-col cleaned_text --label-col label_4class --output-dir models/distilbert_gametox --epochs 2

# CONDA modellek újratanítása (alapértelmezett 4 osztályos beállításokkal)
python -m src.train_lstm
python -m src.train_distilbert

# Asztali grafikus felület indítása 
python -m src.app