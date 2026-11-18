import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import pandas as pd
import numpy as np

class ChatDataset(Dataset):
    def __init__(self, texts, labels, vocab=None, max_len=50):
        self.max_len = max_len
        self.label_map = {'A': 0, 'E': 1, 'I': 2, 'O': 3}
        
        # Ha még nincs vocab (training set), építünk egyet
        if vocab is None:
            self.vocab = self.build_vocab(texts)
        else:
            self.vocab = vocab
            
        self.texts = texts.tolist()
        self.labels = [self.label_map[l] for l in labels]

    def build_vocab(self, texts):
        counter = Counter()
        for text in texts:
            tokens = str(text).split()
            counter.update(tokens)
        
        # Különleges tokenek: <PAD> (kitöltés), <UNK> (ismeretlen szó)
        vocab = {'<PAD>': 0, '<UNK>': 1}
        for word, freq in counter.most_common(10000): # Top 10k szó
            vocab[word] = len(vocab)
        return vocab

    def text_to_indices(self, text):
        tokens = str(text).split()
        indices = [self.vocab.get(token, self.vocab['<UNK>']) for token in tokens]
        
        # Padding vagy truncation (rögzített hosszra hozás)
        if len(indices) < self.max_len:
            indices = indices + [self.vocab['<PAD>']] * (self.max_len - len(indices))
        else:
            indices = indices[:self.max_len]
        return indices

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        indices = self.text_to_indices(self.texts[idx])
        label = self.labels[idx]
        return torch.tensor(indices, dtype=torch.long), torch.tensor(label, dtype=torch.long)