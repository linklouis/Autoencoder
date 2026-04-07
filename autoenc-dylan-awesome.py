
# %% [markdown]
# # Autoencoder

# %% [markdown]
# ### 4/6/2026 | Louis Link

# %% [markdown]
# ---

# %% [markdown]
# ## Setup

# %%
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm
import matplotlib.pyplot as plt
from IPython.display import clear_output

# %%
EPOCHS = 100
BATCH_SIZE = 96
EMBEDDING_DIM = 128
HIDDEN_DIM = 256
LEARNING_RATE = 0.001
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = 'output'
print(f"Using DEVICE: {DEVICE}")

LOAD_MODEL = False
SAVE_MODEL = True
TRAIN = True
MODEL_NAME = 'transformer_ae-bert'

use_amp = False  # AMP has issues with TransformerEncoder - disabled
GRAD_CLIP_MAX_NORM = 1.0
NUM_WORKERS = 2

if torch.cuda.is_available():
    print(f"Using {torch.cuda.device_count()} GPU(s)")

# %% [markdown]
# ## Functions

# %%
def tokenize_function(tokenizer, examples):
    # Padding and truncation to keep the [batch, seq_len] shape consistent
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=100)

# %%
def plot_history(train_hist, val_hist):
    clear_output(wait=True)
    plt.plot(train_hist, label='Train Loss')
    plt.plot(val_hist, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.show()

# %%
def save_model(model, path=f"{MODEL_NAME}.pth", epoch: int = -1):
    path = f'{OUTPUT_DIR}/models/{path}'
    if epoch != -1:
        path = f'{path.split(".pth")[0]}_epoch_{epoch}.pth'
    torch.save(model.state_dict(), path)
    print(f'Model saved to {path}')

# %% [markdown]
# ## Data

# %%
# 1. Load a dataset (e.g., WikiText)
raw_data = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
print(f"Dataset loaded: {len(raw_data)} samples")

# 2. Use a tokenizer that matches your vocab_size of 5000
# We use a pre-trained base but limit it to your specific size
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
VOCAB_SIZE = tokenizer.vocab_size
print(f"Vocabulary size: {VOCAB_SIZE}")

tokenized_data = raw_data.map(lambda x: tokenize_function(tokenizer, x), batched=True)
tokenized_data.set_format(type='torch', columns=['input_ids'])
print(f"Tokenized data ready")
    
# Now this can go into your 'train_loader'!
train_loader = DataLoader(
    tokenized_data, 
    batch_size=BATCH_SIZE, 
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=True
)
print(f"DataLoader ready: {len(train_loader)} batches, batch_size={BATCH_SIZE}")

# %% [markdown]
# ## Model

# %%
class TransformerAE(nn.Module):
    def __init__(self, vocab_size, d_model=128, nhead=4, num_layers=1):
        super().__init__()
        self.d_model = d_model
        
        # 1. Input Layers
        self.embedding = nn.Embedding(vocab_size, d_model)
        # self.pos_encoder = nn.Parameter(torch.randn(1, 100, d_model)) # Max 100 words
        self.register_buffer('pos_encoder', torch.randn(1, 100, d_model))
        
        # 2. The Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # 3. The Bottleneck (The Pinch)
        self.to_latent = nn.Linear(d_model, d_model // 3) # Your n/3 idea
        self.from_latent = nn.Linear(d_model // 3, d_model)
        
        # 4. The Decoder
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        batch_size, seq_len = x.shape
        e = self.embedding(x) + self.pos_encoder[:, :seq_len, :]
        
        # 1. Encode
        memory = self.encoder(e) 
        
        # 2. PINCH
        latent = memory.mean(dim=1) 
        latent_small = self.to_latent(latent) 
        
        # 3. EXPAND
        # We create the sequence from the latent vector
        z = self.from_latent(latent_small).unsqueeze(1).repeat(1, seq_len, 1)
        
        # 4. DECODE (Crucial Change)
        # We pass 'z' as the memory. This forces the decoder to only
        # look at the compressed information.
        output = self.decoder(z, memory=z) 
        return self.out(output)
    
    # Add these inside your TransformerAE class definition
    def encode(self, x):
        seq_len = x.shape[1]
        e = self.embedding(x) + self.pos_encoder[:, :seq_len, :]
        memory = self.encoder(e)
        return self.to_latent(memory.mean(dim=1))

    def decode(self, latent_vector, seq_len):
        z = self.from_latent(latent_vector).unsqueeze(1).repeat(1, seq_len, 1)
        output = self.decoder(z, memory=z)
        return self.out(output)

# %%
# model = TransformerAE(VOCAB_SIZE, EMBEDDING_DIM)
# if LOAD_MODEL:
#     model.load_state_dict(torch.load(f'{OUTPUT_DIR}/models/{MODEL_NAME}_epoch_15.pth'))
#     print("Model loaded successfully!")

# model.to(DEVICE)

# optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
# loss_func = nn.CrossEntropyLoss()

# %%
model = TransformerAE(VOCAB_SIZE, EMBEDDING_DIM)

if LOAD_MODEL:
    print("DEBUG: Loading model...")
    # Use map_location to handle loading checkpoint to GPU properly
    checkpoint = torch.load(f'{OUTPUT_DIR}/models/{MODEL_NAME}_epoch_15.pth', map_location='cuda:0')
    print(f"DEBUG: Loaded checkpoint keys: {list(checkpoint.keys())[:5]}...")
    
    # Check if checkpoint was saved with DataParallel
    if any(k.startswith('module.') for k in checkpoint.keys()):
        print("DEBUG: Checkpoint was saved with DataParallel, removing 'module.' prefix")
        checkpoint = {k.replace('module.', ''): v for k, v in checkpoint.items()}
    
    model.load_state_dict(checkpoint)
    print("DEBUG: Model loaded successfully!")

model.to(DEVICE)

# DataParallel adds overhead for small models - skip it
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs (single model is faster than DataParallel for this size)")

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3
)
loss_func = nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler('cuda') if use_amp else None

# %% [markdown]
# ## Training

# %%
train_hist, val_hist = [], []

# %%
if TRAIN:
    print(f'Training on {len(train_loader.dataset)} samples, {len(train_loader)} batches')
    
    test_batch = next(iter(train_loader))
    test_inputs = test_batch['input_ids'].to(DEVICE)
    test_outputs = model(test_inputs)
    print(f"Forward pass test: {test_outputs.shape}")
    
    for epoch in range(EPOCHS):
        model.train()
        t_loss = 0
        num_batches = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for batch_idx, batch in enumerate(progress_bar):
            inputs = batch['input_ids'].to(DEVICE)
            targets = batch['input_ids'].to(DEVICE)

            if use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = model(inputs)
                    loss = loss_func(outputs.view(-1, outputs.size(-1)), targets.view(-1))
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_MAX_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(inputs)
                loss = loss_func(outputs.view(-1, outputs.size(-1)), targets.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_MAX_NORM)
                optimizer.step()
            optimizer.zero_grad()

            t_loss += loss.item()
            num_batches += 1
            progress_bar.set_postfix({'loss': t_loss / (progress_bar.n + 1)})

        avg_loss = t_loss / num_batches
        train_hist.append(avg_loss)
        scheduler.step(avg_loss)
        
        plot_history(train_hist, val_hist)
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f} - LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        if epoch % 5 == 0:
            save_model(model, epoch=epoch)

    print("Training complete!")

# %%
if SAVE_MODEL:
    save_model(model)

# %% [markdown]
# ## Testing

# %%
def test_sentence(sentence, model, tokenizer):
    curr_model = model.module if isinstance(model, nn.DataParallel) else model
    curr_model.eval()
    with torch.no_grad():
        inputs = tokenizer(sentence, return_tensors="pt", padding="max_length", 
                          truncation=True, max_length=100).to(DEVICE)
        latent_vector = curr_model.encode(inputs['input_ids'])
        decoded_logits = curr_model.decode(latent_vector, seq_len=inputs['input_ids'].size(1))
        decoded_ids = decoded_logits.argmax(dim=-1).squeeze()
        decoded_sentence = tokenizer.decode(decoded_ids.cpu().numpy(), skip_special_tokens=True)
        
        print(f"Original: {sentence}")
        print(f"Reconstructed: {decoded_sentence}")
        print("-" * 50)
        return latent_vector.cpu().numpy(), decoded_sentence

# %%
test_sentences = [
    "The cat sat on the mat.",
    "The dog sat on the mat.",
    "I'm on fire.",
    "I'm on fire!",
    "The dog barked loudly in the night.",
    "This is a test sentence for the autoencoder.",
    "A quick brown fox jumps over the lazy dog.",
    "A completely different sentence to test generalization.",
]

# %%
decoded_results = []
latent_vectors = []
for sentence in test_sentences:
    latent_vector, decoded_sentence = test_sentence(sentence, model, tokenizer)
    latent_vectors.append(latent_vector)
    decoded_results.append(decoded_sentence)

