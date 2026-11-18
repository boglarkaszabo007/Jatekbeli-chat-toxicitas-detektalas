import torch
import torch.nn as nn

class ChatBiLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=64, output_dim=4, n_layers=2, dropout=0.3):
        super(ChatBiLSTM, self).__init__()
        
        # 1. Beágyazási (Embedding) réteg
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # 2. Kétirányú LSTM (BiLSTM) réteg
        self.lstm = nn.LSTM(
            embedding_dim, 
            hidden_dim, 
            num_layers=n_layers, 
            bidirectional=True, 
            batch_first=True, 
            dropout=dropout if n_layers > 1 else 0.0
        )
        
        # 3. Fully Connected (osztályozó) réteg
        # Mivel bidirectional=True, a hidden_dim dupláját kapjuk
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text):
        # text shape: [batch_size, max_len]
        embedded = self.dropout(self.embedding(text))
        
        # LSTM kimenet
        output, (hidden, cell) = self.lstm(embedded)
        
        # Összefűzzük az utolsó forward és backward hidden state-eket
        # hidden shape: [n_layers * 2, batch_size, hidden_dim]
        hidden_cat = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
        
        out = self.fc(self.dropout(hidden_cat))
        return out