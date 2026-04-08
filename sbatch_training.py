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
from datasets import load_dataset, interleave_datasets
from transformers import AutoTokenizer
from tqdm import tqdm
import matplotlib.pyplot as plt
from IPython.display import clear_output
import joblib

# %%
EPOCHS = 500
BATCH_SIZE = 96
EMBEDDING_DIM = 128
HIDDEN_DIM = 256
LATENT_SIZE = 320
LEARNING_RATE = 0.0009
DROPOUT = 0.3
GRAD_CLIP_MAX_NORM = 1.0

LOAD_SEQUENCES = True
SAVE_SEQUENCES = True
LOAD_MODEL = True
SAVE_MODEL = True
TRAIN = True

MODEL_SUFFIX_TO_LOAD = '_epoch_15'
OUTPUT_DIR = 'output/'
DATA_DIR = 'data/'
MODEL_NAME = 'transformer_ae-bert'

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using DEVICE: {DEVICE}")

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
    path = f'{OUTPUT_DIR}models/{path}'
    if epoch != -1:
        path = f'{path.split(".pth")[0]}_epoch_{epoch}.pth'
    torch.save(model.state_dict(), path)
    print(f'Model saved to {path}')

# %%
def test_sentence(sentence, model, tokenizer):
    curr_model = model.module if isinstance(model, nn.DataParallel) else model
    curr_model.eval()
    
    with torch.no_grad():
        # The tokenizer ALREADY creates the mask here
        inputs = tokenizer(sentence, return_tensors="pt", padding="max_length", 
                           truncation=True, max_length=100).to(DEVICE)
        
        # Extract the mask
        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']
        
        # Pass the mask to encode
        latent_vector = curr_model.encode(input_ids, attention_mask)
        
        # --- NEW AUTOREGRESSIVE DECODING ---
        # Generate the sentence token-by-token from the latent vector
        generated_ids = curr_model.generate_from_latent(latent_vector)
        
        # Decode the generated IDs (taking index 0 since batch_size is 1)
        decoded_sentence = tokenizer.decode(generated_ids[0].cpu().numpy(), skip_special_tokens=True)
        
        print(f"Original: {sentence}")
        print(f"Reconstructed: {decoded_sentence}")
        print("-" * 50)
        
        return latent_vector.cpu().numpy(), decoded_sentence 

# %% [markdown]
# ## Data

# %%
from datasets import load_dataset, interleave_datasets

if LOAD_SEQUENCES:
    train_loader, test_loader = joblib.load(DATA_DIR + 'data_loaders.pkl')
    tokenizer = joblib.load(DATA_DIR + 'tokenizer.pkl')
else:
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    # 1. Load the datasets
    print("Downloading TinyStories...")
    tiny_stories = load_dataset("roneneldan/TinyStories", split="train[:1%]")
    
    print("Downloading OpenWebText...")
    narrative_data = load_dataset("Skylion007/openwebtext", split="train[:2%]")

    # Ensure both datasets only have the 'text' column before mixing
    tiny_stories = tiny_stories.select_columns(['text'])
    narrative_data = narrative_data.select_columns(['text'])

    # 2. Mix them together (50/50 split)
    print("Interleaving datasets...")
    mixed_train_data = interleave_datasets([tiny_stories, narrative_data], probabilities=[0.15, 0.85])

    # 3. Create the train/test split
    dataset_split = mixed_train_data.train_test_split(test_size=0.1)
    train_data = dataset_split['train']
    test_data = dataset_split['test']

    # 4. Tokenize both sets
    tokenized_train = train_data.map(lambda x: tokenize_function(tokenizer, x), batched=True, remove_columns=train_data.column_names)
    tokenized_test = test_data.map(lambda x: tokenize_function(tokenizer, x), batched=True, remove_columns=test_data.column_names)

    # 5. Set format for PyTorch
    tokenized_train.set_format(type='torch', columns=['input_ids', 'attention_mask'])
    tokenized_test.set_format(type='torch', columns=['input_ids', 'attention_mask'])
        
    # 6. Create DataLoaders
    train_loader = DataLoader(tokenized_train, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(tokenized_test, batch_size=BATCH_SIZE, shuffle=False)

    print(f'Dataset creation successful, total size: {len(train_loader) + len(test_loader)}')   # Probably not technically the best way to do this

    if SAVE_SEQUENCES:
        joblib.dump((train_loader, test_loader), DATA_DIR + 'data_loaders.pkl')
        joblib.dump(tokenizer, DATA_DIR + 'tokenizer.pkl')

VOCAB_SIZE = tokenizer.vocab_size

# %% [markdown]
# ## Model

# %%
class TransformerAE(nn.Module):
    def __init__(self, vocab_size, d_model=128, nhead=4, num_layers=2):
        super().__init__()
        self.d_model = d_model
        
        # 1. Input Layers
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.register_buffer('pos_encoder', torch.randn(1, 100, d_model))
        
        # 2. The Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, batch_first=True, dropout=DROPOUT)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # 3. The Bottleneck
        self.to_latent = nn.Linear(d_model, LATENT_SIZE) 
        self.from_latent = nn.Linear(LATENT_SIZE, d_model)
        
        # 4. The Decoder
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, batch_first=True, dropout=DROPOUT)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        
        self.out = nn.Linear(d_model, vocab_size)

    def encode(self, x, mask):
        # x shape: [batch, 100]
        # mask shape: [batch, 100] (1 for word, 0 for pad)
        
        e = self.embedding(x) + self.pos_encoder[:, :x.size(1), :]
        memory = self.encoder(e) # [batch, 100, 128]
        
        # 1. Zero out the padding vectors
        # We expand the mask to [batch, 100, 1] to match memory
        expanded_mask = mask.unsqueeze(-1).float()
        masked_memory = memory * expanded_mask
        
        # 2. Sum only the real words
        sum_embeddings = torch.sum(masked_memory, dim=1)
        
        # 3. Divide by the actual number of words (not 100!)
        num_words = torch.clamp(expanded_mask.sum(dim=1), min=1e-9)
        masked_mean = sum_embeddings / num_words
        
        return self.to_latent(masked_mean)

    def decode(self, latent_vector, tgt_seq, tgt_mask=None):
        # 1. Embed the target sequence (the text we are generating)
        tgt_emb = self.embedding(tgt_seq) + self.pos_encoder[:, :tgt_seq.size(1), :]
        
        # 2. The latent vector acts as the context/memory for the whole sentence
        # We unsqueeze it to shape [batch, 1, d_model] so the decoder can attend to it
        memory = self.from_latent(latent_vector).unsqueeze(1)
        
        # 3. Pass through Transformer Decoder with a causal mask
        output = self.decoder(tgt=tgt_emb, memory=memory, tgt_mask=tgt_mask)
        
        return self.out(output)

    def forward(self, x, mask=None):
        if mask is None:
            mask = torch.ones_like(x)
            
        # Step 1: Encode the FULL sequence to get the latent representation
        latent_vector = self.encode(x, mask)
        
        # Step 2: Shift the decoder input (drop the last token)
        # If x is [CLS, The, dog, SEP], decoder_input is [CLS, The, dog]
        decoder_input = x[:, :-1]
        seq_len = decoder_input.size(1)
        
        # Step 3: Generate causal mask for the shifted sequence
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(x.device)
        
        # Step 4: Decode
        return self.decode(latent_vector, tgt_seq=decoder_input, tgt_mask=causal_mask)

    def generate_from_latent(self, latent_vector, start_token_id=101, end_token_id=102, max_len=100):
        """
        Generates a sentence token-by-token from a latent vector.
        Assumes bert-base-uncased token IDs: [CLS] = 101, [SEP] = 102.
        """
        self.eval()
        
        with torch.no_grad():
            batch_size = latent_vector.size(0)
            device = latent_vector.device
            
            # 1. Expand latent vector into memory for the decoder
            memory = self.from_latent(latent_vector).unsqueeze(1) # [batch, 1, d_model]
            
            # 2. Initialize the sequence with the starting [CLS] token
            # Shape: [batch, 1]
            current_seq = torch.full((batch_size, 1), start_token_id, dtype=torch.long, device=device)
            
            # 3. Autoregressive generation loop
            for _ in range(max_len - 1):
                seq_len = current_seq.size(1)
                
                # Embed the sequence generated so far
                seq_emb = self.embedding(current_seq) + self.pos_encoder[:, :seq_len, :]
                
                # Generate causal mask for the current sequence length
                causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(device)
                
                # Pass through the decoder
                output = self.decoder(tgt=seq_emb, memory=memory, tgt_mask=causal_mask)
                logits = self.out(output)
                
                # Look ONLY at the prediction for the very last token in the sequence
                next_token_logits = logits[:, -1, :]
                next_token_id = next_token_logits.argmax(dim=-1).unsqueeze(1)
                
                # Append the new token to our sequence
                current_seq = torch.cat([current_seq, next_token_id], dim=1)
                
                # Optional: Stop early if generating for a single sequence and it outputs [SEP]
                if batch_size == 1 and next_token_id.item() == end_token_id:
                    break
                    
            return current_seq

# %%
model = TransformerAE(VOCAB_SIZE, EMBEDDING_DIM)

if LOAD_MODEL:
    print("DEBUG: Loading model...")
    # Use map_location to handle loading checkpoint to GPU properly
    checkpoint = torch.load(f'{OUTPUT_DIR}models/{MODEL_NAME}{MODEL_SUFFIX_TO_LOAD}.pth', map_location='cuda:0')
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

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3
)
loss_func = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=tokenizer.pad_token_id)

# %% [markdown]
# ## Training

# %%
train_hist, val_hist = [], []
epoch = 1
sentences = []

# %%
if TRAIN:
    print(f'Training on {len(train_loader.dataset)} samples, {len(train_loader)} batches')
    
    test_batch = next(iter(train_loader))
    test_inputs = test_batch['input_ids'].to(DEVICE)
    test_outputs = model(test_inputs)
    print(f"Forward pass test: {test_outputs.shape}")
    
    while epoch < EPOCHS + 1:
        model.train()
        t_loss = 0
        num_batches = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

        for batch_idx, batch in enumerate(progress_bar):
            inputs = batch['input_ids'].to(DEVICE)
            mask = batch['attention_mask'].to(DEVICE)
            
            # SHIFT TARGETS: Drop the first token (the [CLS] token)
            # If inputs are [CLS, The, dog, SEP], targets are [The, dog, SEP]
            targets = batch['input_ids'][:, 1:].to(DEVICE)

            outputs = model(inputs, mask)
            loss = loss_func(outputs.view(-1, outputs.size(-1)), targets.view(-1))
            t_loss += loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_MAX_NORM)
            optimizer.step()
            optimizer.zero_grad()

            num_batches += 1
            progress_bar.set_postfix({'training loss': t_loss / (progress_bar.n + 1)})

        avg_loss = t_loss / num_batches
        train_hist.append(avg_loss)
        scheduler.step(avg_loss)

        model.eval()
        v_loss = 0
        with torch.no_grad():
            for v_batch in test_loader:
                v_inputs = v_batch['input_ids'].to(DEVICE)
                v_mask = v_batch['attention_mask'].to(DEVICE)
                
                v_targets = v_batch['input_ids'][:, 1:].to(DEVICE)

                v_outputs = model(v_inputs, v_mask)
                v_loss += loss_func(v_outputs.view(-1, v_outputs.size(-1)), v_targets.view(-1)).item()
        
        avg_val_loss = v_loss / len(test_loader)
        val_hist.append(avg_val_loss)
        
        plot_history(train_hist, val_hist)
        print(f"Epoch {epoch}/{EPOCHS} - Loss: {avg_loss:.4f} - LR: {optimizer.param_groups[0]['lr']:.6f}")

        v, reconstructed = test_sentence("The cat sat on the mat.", model, tokenizer)
        sentences.append(reconstructed)
        for i, sentence in enumerate(sentences):
            print(f'Epoch {i + 1}: {sentence}')
        
        if (epoch) % 5 == 0:
            save_model(model, epoch=epoch)
            plt.savefig(f'output/progress/loss_{epoch}')
        
        epoch += 1

    print("Training complete!")

# %%
if SAVE_MODEL:
    save_model(model)

# %% [markdown]
# ## Testing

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
    "As with previous Valkyira Chronicles games , Valkyria Chronicles III is a tactical role @-@ playing game where players take control of a military unit and take part in missions against enemy forces . Stories are told through comic book @-@ like panels with animated character portraits , with characters speaking partia"
]

# %%
decoded_results = []
latent_vectors = []
for sentence in test_sentences:
    latent_vector, decoded_sentence = test_sentence(sentence, model, tokenizer)
    latent_vectors.append(latent_vector)
    decoded_results.append(decoded_sentence)

# print('Latent Vectors\t\tDecoded Sentences')
# for latent_vector, decoded_sentence in zip(latent_vectors, decoded_results):
#     print(f'{latent_vector}\t{decoded_sentence}')

# %% [markdown]
# ## Experiments

# %% [markdown]
# ### TODO
# - present vs past tense
# - capitalized vs non-capitalized
# - happy vs sad
# - sentence w/ exclamation mark vs period
# - Some kind of specific contextual difference between 2 sentances


