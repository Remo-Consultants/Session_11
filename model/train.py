# model/train.py

import torch
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from model.transformer import BPETransformer
from tokenizers import Tokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load the trained tokenizer
tokenizer = Tokenizer.from_file("tokenizer/bpe_tokenizer.json")

# 2. Define Dataset for time series REGRESSION
class TimeSeriesRegressionDataset(Dataset):
    def __init__(self, text_file, tokenizer, seq_len=256):
        with open(text_file, "r") as f:
            self.lines = [line.strip() for line in f if line.strip()]
        self.tokenizer = tokenizer
        self.seq_len = seq_len

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, idx):
        line = self.lines[idx]
        
        # --- CHANGE: Get both token IDs and the original numerical values ---
        encoding = self.tokenizer.encode(line)
        ids = encoding.ids
        
        # We also need the raw numerical values for the target
        numerical_values = [float(n) for n in line.split()]

        # Prepare input tokens and target numerical values
        input_ids = ids[:-1][:self.seq_len]
        target_values = numerical_values[1:][:self.seq_len]

        # Pad if needed
        pad_len = self.seq_len - len(input_ids)
        if pad_len > 0:
            input_ids += [0] * pad_len # Assuming 0 is pad token
            target_values += [0.0] * pad_len # Pad targets with 0.0

        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(target_values, dtype=torch.float)

# 3. Dataloader setup
SEQ_LEN = 256
BATCH_SIZE = 32
dataset = TimeSeriesRegressionDataset("data/tokenizer_sequences.txt", tokenizer, seq_len=SEQ_LEN)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# 4. Initialize model, optimizer, loss
VOCAB_SIZE = tokenizer.get_vocab_size()
model = BPETransformer(
    vocab_size=VOCAB_SIZE,
    embed_dim=256,
    num_layers=6,
    num_heads=8,
    ff_dim=512,
    dropout=0.2,
    max_seq_len=SEQ_LEN
).to(DEVICE)

optimizer = optim.Adam(model.parameters(), lr=1e-4) # Consider a smaller learning rate
loss_fn = torch.nn.MSELoss()
# --- NEW: Initialize scheduler ---
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)




# 5. Training loop
EPOCHS = 500 # Can start with a moderate number
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for input_ids, target_values in loader:
        input_ids = input_ids.to(DEVICE)
        target_values = target_values.to(DEVICE)
        optimizer.zero_grad()
        
        # Model now outputs shape (batch, seq_len)
        predicted_values = model(input_ids)
        
        # --- CHANGE: Calculate loss between predicted and actual numerical values ---
        loss = loss_fn(predicted_values, target_values)
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.6f}") # Print with more precision

    scheduler.step(avg_loss)

# 6. Save model
torch.save(model.state_dict(), "model/bpe_transformer.pth")
print("Training complete. Model saved to 'model/bpe_transformer.pth'.")