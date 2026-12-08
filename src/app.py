from pathlib import Path
import json
import re
import tkinter as tk
from tkinter import ttk
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.model import ChatBiLSTM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_CLASS_NAMES = ["O", "A", "E", "I"]

MODEL_LABEL_OVERRIDES: dict[str, dict[int, str]] = {
    "distilbert_conda": {
        0: "A",
        1: "E",
        2: "I",
        3: "O",
    },
    "bilstm_conda": {
        0: "A",
        1: "E",
        2: "I",
        3: "O",
    },
    "distilbert_gametox": {
        0: "O",
        1: "E",
    },
    "bilstm_gametox": {
        0: "O",
        1: "E",
    },
}

EN_TOXIC_REPLACEMENTS: list[tuple[str, str]] = [
    (r"\bmother\s*fucker\b", "frustrating play"),
    (r"\bmotherfucker\b", "frustrating play"),
    (r"\bmom\s*fucker\b", "frustrating play"),
    (r"\bfuck\s*your?\s*mom\b", "let's stay focused on the game"),
    (r"\bfuck\s*you\b", "I disagree with that call"),
    (r"\bfucking\s+shit\b", "that went really wrong"),
    (r"\bfucking\s+dick\b", "bad move"),
    (r"\bfucking\s+asshole\b", "really frustrating play"),
    (r"\bfucking\b", ""),
    (r"\bfuck\b", "that went wrong"),
    (r"\basshole\b", "bad call"),
    (r"\bbutthole\b", "bad call"),
    (r"\bdickhead\b", "careless move"),
    (r"\bdick\b", "bad move"),
    (r"\bshit\b", "mess"),
    (r"\bbitch\b", "annoying move"),
    (r"\bidiot\b", "mistake"),
    (r"\bstupid\b", "unwise"),
    (r"\bnoob\b", "newer player"),
    (r"\btrash\b", "rough round"),
    (r"\bretard(?:ed)?\b", "reckless"),
    (r"\bshut\s+up\b", "let's pause and regroup"),
]

HU_TOXIC_REPLACEMENTS: list[tuple[str, str]] = [
    (r"\banyád\w*\b", "figyeljünk a játékra"),
    (r"\bkurva\w*\b", "nagyon félrement"),
    (r"\bfasz\w*\b", "rossz húzás"),
    (r"\bgeci\w*\b", "nagyon bosszantó"),
    (r"\bhülye\w*\b", "figyelmetlen"),
    (r"\bidióta\w*\b", "rossz döntés"),
    (r"\bbarom\w*\b", "meggondolatlan"),
    (r"\bnoob\w*\b", "kezdő"),
]

FORBIDDEN_LEFTOVER_PATTERN = re.compile(
    r"\b(fuck\w*|shit\w*|asshole\w*|butthole\w*|dick\w*|bitch\w*|idiot\w*|retard\w*|"
    r"kurva\w*|anyád\w*|fasz\w*|geci\w*|hülye\w*|idióta\w*|barom\w*)\b",
    flags=re.IGNORECASE,
)


def clean_chat_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def detect_language(text: str) -> str:
    lowered = text.lower()
    if re.search(r"[áéíóöőúüű]", lowered):
        return "hu"
    hu_markers = {"nem", "hogy", "meg", "az", "egy", "és", "már", "csak", "ne", "mit", "miért", "srácok", "csapat"}
    tokens = set(re.findall(r"\b\w+\b", lowered))
    if len(tokens & hu_markers) >= 1 and not (tokens & {"the", "you", "your", "go", "mid", "top", "bot", "fuck", "shit"}):
        return "hu"
    return "en"


def _apply_replacements(text: str, rules: list[tuple[str, str]]) -> tuple[str, list[str]]:
    result = text
    matched_rules: list[str] = []
    for pattern, replacement in rules:
        if re.search(pattern, result, flags=re.IGNORECASE):
            matched_rules.append(f"{pattern} -> '{replacement}'")
            result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    result = re.sub(r"\s+", " ", result).strip(" ,.-!?")
    return result, matched_rules


def rephrase_message(
    text: str,
    label: str,
    confidence: float,
    rewrite_action: bool = False,
) -> tuple[str | None, str]:
    """
    Visszaadja az átfogalmazott szöveget (vagy None-t) és a működési mód leírását.
    """
    cleaned = clean_chat_text(text)
    if not cleaned:
        return None, "üres bemenet"

    if label == "O":
        return None, "nincs szükség módosításra (O osztály)"

    if label == "A" and not rewrite_action:
        return None, "kikapcsolva (A osztály átfogalmazása nincs bejelölve)"

    lang = detect_language(cleaned)
    mild_punct = re.sub(r"!{2,}", "!", cleaned)

    if label == "E":
        if lang == "hu":
            sanitized, matched = _apply_replacements(mild_punct, HU_TOXIC_REPLACEMENTS)
            if not sanitized or FORBIDDEN_LEFTOVER_PATTERN.search(sanitized) or not matched:
                return (
                    "Kulturáltabban: ez a helyzet most nem sikerült jól, próbáljuk meg higgadtabban.",
                    "biztonsági tartalék sablon (HU – nem volt pontos szótári találat vagy maradt tiltott elem)",
                )
            return (
                f"Kulturáltabban: {sanitized[0].upper() + sanitized[1:]}",
                f"szabályalapú szótáras csere (HU, {len(matched)} találat)",
            )
        else:
            sanitized, matched = _apply_replacements(mild_punct, EN_TOXIC_REPLACEMENTS)
            if not sanitized or FORBIDDEN_LEFTOVER_PATTERN.search(sanitized) or not matched:
                return (
                    "Polite version: that didn't go as planned, let's stay calm and reset.",
                    "biztonsági tartalék sablon (EN – nem volt pontos szótári találat vagy maradt tiltott elem)",
                )
            return (
                f"Polite version: {sanitized[0].upper() + sanitized[1:]}",
                f"szabályalapú szótáras csere (EN, {len(matched)} találat)",
            )

    if label == "I":
        if lang == "hu":
            sanitized, matched = _apply_replacements(mild_punct, HU_TOXIC_REPLACEMENTS)
            if FORBIDDEN_LEFTOVER_PATTERN.search(sanitized):
                return (
                    "Egyértelműbben: szerintem itt most más megoldásra lenne szükség.",
                    "biztonsági tartalék sablon (I osztály, HU)",
                )
            mode = f"implikált egyértelműsítés + {len(matched)} szótári csere (HU)" if matched else "implikált egyértelműsítő sablon (HU)"
            return f"Egyértelműbben: szólni szeretnék, hogy itt más megoldásra van szükség ({sanitized}).", mode
        else:
            sanitized, matched = _apply_replacements(mild_punct, EN_TOXIC_REPLACEMENTS)
            if FORBIDDEN_LEFTOVER_PATTERN.search(sanitized):
                return (
                    "Clearer version: I think we need a different approach here.",
                    "biztonsági tartalék sablon (I osztály, EN)",
                )
            mode = f"implikált egyértelműsítés + {len(matched)} szótári csere (EN)" if matched else "implikált egyértelműsítő sablon (EN)"
            return f"Clearer version: let's try a different approach here ({sanitized}).", mode

    if label == "A":
        if lang == "hu":
            return f"Csapathívás: {mild_punct}", "akcióhívás formázó sablon (HU)"
        return f"Team call: {mild_punct}", "akcióhívás formázó sablon (EN)"

    return None, "ismeretlen kategória"


def evaluate_classification(label: str, confidence: float, probs: dict[str, float]) -> str:
    sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)

    if label == "O":
        base = "Semleges / rendben lévő üzenet — nem igényel átfogalmazást."
    elif label == "E":
        base = "Nyílt toxicitás (E) — szelídített átfogalmazás javasolt."
    elif label == "I":
        base = "Implikált / szarkasztikus üzenet (I) — egyértelműbb átfogalmazás javasolt."
    elif label == "A":
        base = "Akcióhívás / koordináció (A)."
    else:
        base = f"Besorolt kategória: {label}."

    if len(sorted_probs) > 1:
        second_label, second_prob = sorted_probs[1]
        if confidence - second_prob < 0.15:
            return f"{base} (Közel áll a(z) '{second_label}' osztály: {second_prob:.1%}.)"

    return base


class VocabTokenizer:
    def __init__(self, stoi: dict[str, int], max_len: int = 50) -> None:
        self.stoi = stoi
        self.max_len = max_len
        self.pad_id = int(stoi.get("<pad>", stoi.get("<PAD>", 0)))
        self.unk_id = int(stoi.get("<unk>", stoi.get("<UNK>", 1 if 1 in stoi.values() else self.pad_id)))

    def encode(self, text: str) -> torch.Tensor:
        tokens = text.lower().split()
        ids = [int(self.stoi.get(tok, self.unk_id)) for tok in tokens[: self.max_len]]
        if len(ids) < self.max_len:
            ids.extend([self.pad_id] * (self.max_len - len(ids)))
        return torch.tensor([ids], dtype=torch.long)


class ModelManager:
    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._cache: dict[str, tuple[str, object, object, dict[int, str]]] = {}

    def list_models(self) -> list[str]:
        if not self.models_dir.exists():
            return []

        candidates: list[str] = []

        for item in sorted(self.models_dir.iterdir(), key=lambda p: p.name.lower()):
            if item.is_dir():
                if (item / "config.json").exists():
                    candidates.append(item.name)
                for ckpt in sorted(
                    [c for c in item.iterdir() if c.is_dir() and c.name.startswith("checkpoint-")],
                    key=lambda p: p.name.lower(),
                ):
                    if (ckpt / "config.json").exists():
                        candidates.append(f"{item.name}/{ckpt.name}")
            elif item.is_file() and item.suffix.lower() in {".pt", ".pth"}:
                candidates.append(item.name)

        return candidates

    def _load_external_label_map(self, model_key: str, target_path: Path) -> dict[int, str] | None:
        short_name = Path(model_key).name
        stem_name = target_path.stem
        for lookup_key in (model_key, short_name, stem_name):
            if lookup_key in MODEL_LABEL_OVERRIDES and MODEL_LABEL_OVERRIDES[lookup_key]:
                return dict(MODEL_LABEL_OVERRIDES[lookup_key])

        search_dirs = [target_path if target_path.is_dir() else target_path.parent, self.models_dir]
        candidate_names = [
            f"{stem_name}_label_map.json",
            "label_map.json",
            "id2label.json",
            "classes.json",
        ]
        for folder in search_dirs:
            for fname in candidate_names:
                candidate = folder / fname
                if candidate.exists():
                    try:
                        data = json.loads(candidate.read_text(encoding="utf-8"))
                        if isinstance(data, dict) and "id2label" in data and isinstance(data["id2label"], dict):
                            data = data["id2label"]
                        if isinstance(data, dict):
                            parsed = {int(k): str(v) for k, v in data.items()}
                            if parsed:
                                return parsed
                        if isinstance(data, list) and data:
                            return {idx: str(name) for idx, name in enumerate(data)}
                    except Exception:
                        continue
        return None

    def _normalize_id2label(
        self,
        raw_id2label: dict | None,
        num_labels: int,
        external_map: dict[int, str] | None = None,
    ) -> dict[int, str]:
        if external_map:
            return {
                idx: external_map.get(idx, DEFAULT_CLASS_NAMES[idx] if idx < len(DEFAULT_CLASS_NAMES) else f"C{idx}")
                for idx in range(num_labels)
            }

        normalized_raw: dict[int, str] = {}
        if isinstance(raw_id2label, dict):
            for k, v in raw_id2label.items():
                try:
                    normalized_raw[int(k)] = str(v)
                except (ValueError, TypeError):
                    continue

        result: dict[int, str] = {}
        for idx in range(num_labels):
            label = normalized_raw.get(idx)
            if not label or label.upper().startswith("LABEL_"):
                label = DEFAULT_CLASS_NAMES[idx] if idx < len(DEFAULT_CLASS_NAMES) else f"C{idx}"
            result[idx] = label
        return result

    def _load_bilstm_vocab(self, target_path: Path, checkpoint: dict) -> dict[str, int]:
        if isinstance(checkpoint.get("vocab"), dict) and checkpoint["vocab"]:
            return {str(k): int(v) for k, v in checkpoint["vocab"].items()}

        vocab_candidates = [
            target_path.with_name(f"{target_path.stem}_vocab.json"),
            target_path.parent / "vocab.json",
        ]
        for vc in vocab_candidates:
            if vc.exists():
                data = json.loads(vc.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data:
                    return {str(k): int(v) for k, v in data.items()}

        raise ValueError(
            f"A '{target_path.name}' BiLSTM modellhez nem található szótár (vocab). "
            "Futtasd újra a src/train_lstm.py-t, hogy elmentse a szótárt is."
        )

    def load_model(self, model_key: str):
        if model_key in self._cache:
            return self._cache[model_key]

        target_path = self.models_dir / model_key
        if not target_path.exists():
            raise FileNotFoundError(f"Nem található a modell: {target_path}")

        external_map = self._load_external_label_map(model_key, target_path)

        if target_path.is_dir() and (target_path / "config.json").exists():
            tokenizer = AutoTokenizer.from_pretrained(target_path)
            model = AutoModelForSequenceClassification.from_pretrained(target_path)
            model.to(self.device)
            model.eval()
            id2label = self._normalize_id2label(
                getattr(model.config, "id2label", None),
                int(model.config.num_labels),
                external_map=external_map,
            )
            bundle = ("hf", tokenizer, model, id2label)
            self._cache[model_key] = bundle
            return bundle

        if target_path.is_file() and target_path.suffix.lower() in {".pt", ".pth"}:
            checkpoint = torch.load(target_path, map_location=self.device)
            if not isinstance(checkpoint, dict):
                raise ValueError("A .pt checkpointnak szótár formátumúnak kell lennie a BiLSTM betöltéséhez.")

            stoi = self._load_bilstm_vocab(target_path, checkpoint)
            cfg = checkpoint.get("config") or {}
            num_classes = int(cfg.get("output_dim", len(external_map) if external_map else 4))
            max_len = int(cfg.get("max_len", 50))

            model = ChatBiLSTM(
                vocab_size=int(cfg.get("vocab_size", len(stoi))),
                embedding_dim=int(cfg.get("embedding_dim", 128)),
                hidden_dim=int(cfg.get("hidden_dim", 64)),
                output_dim=num_classes,
                n_layers=int(cfg.get("n_layers", 2)),
            )
            state_dict = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()

            tokenizer = VocabTokenizer(stoi=stoi, max_len=max_len)
            id2label = self._normalize_id2label(checkpoint.get("id2label"), num_classes, external_map=external_map)

            bundle = ("bilstm", tokenizer, model, id2label)
            self._cache[model_key] = bundle
            return bundle

        raise ValueError(f"Ismeretlen vagy hiányos modellstruktúra: {target_path}")

    def predict(self, model_key: str, text: str) -> tuple[str, int, float, dict[str, float], dict[int, str]]:
        kind, tokenizer, model, id2label = self.load_model(model_key)
        prepared = clean_chat_text(text)

        with torch.no_grad():
            if kind == "hf":
                inputs = tokenizer(
                    prepared,
                    return_tensors="pt",
                    truncation=True,
                    max_length=128,
                    padding=True,
                )
                model_inputs = {k: v.to(self.device) for k, v in inputs.items()}
                logits = model(**model_inputs).logits
            else:
                input_ids = tokenizer.encode(prepared).to(self.device)
                logits = model(input_ids)

            probs_tensor = torch.softmax(logits.squeeze(0), dim=-1).cpu()

        probs_dict = {id2label[i]: float(probs_tensor[i].item()) for i in range(len(probs_tensor))}
        best_idx = int(torch.argmax(probs_tensor).item())
        best_label = id2label[best_idx]
        best_conf = float(probs_tensor[best_idx].item())
        return best_label, best_idx, best_conf, probs_dict, id2label


class ChatModeratorApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Chat Toxikus- és Szándék-elemző")
        self.root.geometry("800x580")

        self.manager = ModelManager(MODELS_DIR)
        available_models = self.manager.list_models()

        top_frame = ttk.Frame(root, padding=10)
        top_frame.pack(fill=tk.X)

        ttk.Label(top_frame, text="Modell:").pack(side=tk.LEFT, padx=(0, 6))
        self.model_var = tk.StringVar(value=available_models[0] if available_models else "")
        self.model_combo = ttk.Combobox(
            top_frame,
            textvariable=self.model_var,
            values=available_models,
            state="readonly",
            width=42,
        )
        self.model_combo.pack(side=tk.LEFT, padx=(0, 8))

        self.reload_btn = ttk.Button(top_frame, text="Frissítés", command=self.refresh_models)
        self.reload_btn.pack(side=tk.LEFT, padx=(0, 12))

        self.rewrite_action_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            top_frame,
            text="A (Action) osztályt is átfogalmazza",
            variable=self.rewrite_action_var,
        ).pack(side=tk.LEFT)

        log_frame = ttk.Frame(root, padding=(10, 0, 10, 6))
        log_frame.pack(fill=tk.BOTH, expand=True)

        self.log_text = tk.Text(log_frame, wrap=tk.WORD, state=tk.DISABLED, font=("Segoe UI", 10))
        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)

        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        input_frame = ttk.Frame(root, padding=10)
        input_frame.pack(fill=tk.X)

        self.input_var = tk.StringVar()
        self.entry = ttk.Entry(input_frame, textvariable=self.input_var, font=("Segoe UI", 10))
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.entry.bind("<Return>", lambda _event: self.on_send())
        self.entry.focus_set()

        self.send_btn = ttk.Button(input_frame, text="Küldés és értékelés", command=self.on_send)
        self.send_btn.pack(side=tk.LEFT)

        if not available_models:
            self.append_log(f"Figyelem: nem találtam betölthető modellt itt: {MODELS_DIR}")
        else:
            self.append_log(f"Elérhető modellek ({len(available_models)}): {', '.join(available_models)}")

    def refresh_models(self) -> None:
        models = self.manager.list_models()
        self.model_combo["values"] = models
        if models and self.model_var.get() not in models:
            self.model_var.set(models[0])
        elif not models:
            self.model_var.set("")
        self.append_log(f"Modelllista frissítve ({len(models)} db): {', '.join(models) if models else 'nincs'}")

    def append_log(self, block: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, block + "\n" + "-" * 68 + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def on_send(self) -> None:
        raw_text = self.input_var.get()
        if not raw_text.strip():
            return

        model_name = self.model_var.get()
        if not model_name:
            self.append_log("Hiba: nincs kiválasztott modell.")
            return

        self.input_var.set("")

        try:
            label, best_idx, conf, probs, id2label = self.manager.predict(model_name, raw_text)
        except Exception as exc:
            self.append_log(f"Hiba a predikció során ({model_name}): {exc}")
            return

        prob_str = ", ".join(f"{k}: {v:.1%}" for k, v in probs.items())
        mapping_str = ", ".join(f"{k}->{v}" for k, v in sorted(id2label.items()))
        assessment = evaluate_classification(label, conf, probs)
        rewritten, rewrite_mode = rephrase_message(
            raw_text,
            label=label,
            confidence=conf,
            rewrite_action=self.rewrite_action_var.get(),
        )

        lines = [
            f"Modell: {model_name}  [kiosztás: {mapping_str}]",
            f"Üzenet: {clean_chat_text(raw_text)}",
            f"Besorolás: {label} (idx={best_idx}, {conf:.1%})  [{prob_str}]",
            f"Értékelés: {assessment}",
            f"Átfogalmazási mód: {rewrite_mode}",
        ]
        if rewritten:
            lines.append(f"Átfogalmazott javaslat: {rewritten}")

        self.append_log("\n".join(lines))


def main() -> None:
    root = tk.Tk()
    ChatModeratorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()