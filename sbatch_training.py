import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer
from tqdm import tqdm
import matplotlib.pyplot as plt
import joblib
from accelerate import Accelerator
import warnings

# Suppress annoying Hugging Face warnings in the terminal
warnings.filterwarnings("ignore")

# ==========================================
# Configuration & Hyperparameters
# ==========================================
# -- Architecture --
EMBEDDING_DIM = 256 # The size of the vector that represents each word in th sentence
NUM_HEADS = 8       # The number of heads in the encoder and decoder   
NUM_LAYERS = 2      # The number of transformer layers in the encoder and decoder
LATENT_SIZE = 320   # The size of the latent vector
MAX_SENTENCE_LENGTH = 100   # The max number of tokens that the model can consider

# -- Training --
EPOCHS = 500
BATCH_SIZE = 128
LEARNING_RATE = 0.0009
DROPOUT = 0.3
GRAD_CLIP_MAX_NORM = 1.0
TOTAL_SENTENCES = 550_000   # The total number of sentences in the combined dataset

# -- Save/Load
LOAD_SEQUENCES = False  # Load the saved data if True, else rebuilds the dataset
SAVE_SEQUENCES = False
LOAD_MODEL = True
SAVE_MODEL = True
TRAIN = True

# -- File Management --
MODEL_SUFFIX_TO_LOAD = '_epoch_20'
OUTPUT_DIR = 'output/'
DATA_DIR = 'data/'
MODEL_NAME = 'transformer_ae-bert'

# -- Device Setup --
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using DEVICE: {DEVICE}")

# Ensure output directories exist
os.makedirs(f'{OUTPUT_DIR}models', exist_ok=True)
os.makedirs(f'{OUTPUT_DIR}progress', exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ==========================================
# Model Definition
# ==========================================
class TransformerAE(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, sentence_len):
        super().__init__()
        self.d_model = d_model
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.register_buffer('pos_encoder', torch.randn(1, sentence_len, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, batch_first=True, dropout=DROPOUT)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        
        self.to_latent = nn.Linear(d_model, LATENT_SIZE) 
        self.from_latent = nn.Linear(LATENT_SIZE, d_model)
        
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, batch_first=True, dropout=DROPOUT)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        
        self.out = nn.Linear(d_model, vocab_size)

    def encode(self, x, mask):
        e = self.embedding(x) + self.pos_encoder[:, :x.size(1), :]
        memory = self.encoder(e) 
        
        expanded_mask = mask.unsqueeze(-1).float()
        masked_memory = memory * expanded_mask
        sum_embeddings = torch.sum(masked_memory, dim=1)
        num_words = torch.clamp(expanded_mask.sum(dim=1), min=1e-9)
        masked_mean = sum_embeddings / num_words
        
        return self.to_latent(masked_mean)

    def decode(self, latent_vector, tgt_seq, tgt_mask=None):
        tgt_emb = self.embedding(tgt_seq) + self.pos_encoder[:, :tgt_seq.size(1), :]
        memory = self.from_latent(latent_vector).unsqueeze(1)
        output = self.decoder(tgt=tgt_emb, memory=memory, tgt_mask=tgt_mask)
        return self.out(output)

    def forward(self, x, mask=None):
        if mask is None:
            mask = torch.ones_like(x)
            
        latent_vector = self.encode(x, mask)
        decoder_input = x[:, :-1]
        seq_len = decoder_input.size(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(x.device)
        return self.decode(latent_vector, tgt_seq=decoder_input, tgt_mask=causal_mask)

    def generate_from_latent(self, latent_vector, start_token_id=101, end_token_id=102, max_len=100):
        self.eval()
        with torch.no_grad():
            batch_size = latent_vector.size(0)
            device = latent_vector.device
            
            memory = self.from_latent(latent_vector).unsqueeze(1) 
            current_seq = torch.full((batch_size, 1), start_token_id, dtype=torch.long, device=device)
            
            for _ in range(max_len - 1):
                seq_len = current_seq.size(1)
                seq_emb = self.embedding(current_seq) + self.pos_encoder[:, :seq_len, :]
                causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(device)
                
                output = self.decoder(tgt=seq_emb, memory=memory, tgt_mask=causal_mask)
                logits = self.out(output)
                
                next_token_logits = logits[:, -1, :]
                next_token_id = next_token_logits.argmax(dim=-1).unsqueeze(1)
                current_seq = torch.cat([current_seq, next_token_id], dim=1)
                
                if batch_size == 1 and next_token_id.item() == end_token_id:
                    break
                    
            return current_seq

# ==========================================
# Helper Functions
# ==========================================
def tokenize_function(tokenizer, examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=100)

def create_custom_dataset_mix(dataset_configs, total_examples, accelerator):
    loaded_slices = []
    
    for config in dataset_configs:
        num_rows = int(total_examples * config["weight"])
        if accelerator.is_main_process:
            print(f"Loading {num_rows} examples from {config['path']}...")
        
        split_str = f"train[:{num_rows}]"
        
        if config.get("name"):
            ds = load_dataset(config["path"], config["name"], split=split_str)
        else:
            ds = load_dataset(config["path"], split=split_str)
            
        ds = ds.select_columns(['text'])
        loaded_slices.append(ds)
        
    if accelerator.is_main_process:
        print("Concatenating and shuffling datasets...")
        
    mixed_dataset = concatenate_datasets(loaded_slices)
    mixed_dataset = mixed_dataset.shuffle(seed=42)
    return mixed_dataset

def plot_history(train_hist, val_hist, epoch):
    plt.figure()
    plt.plot(train_hist, label='Train Loss')
    plt.plot(val_hist, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.savefig(f'{OUTPUT_DIR}progress/loss_{epoch}.png')
    plt.close()

def save_model(model, optimizer, epoch, path=f"{MODEL_NAME}.pth"):
    path = f'{OUTPUT_DIR}models/{path.split(".pth")[0]}_epoch_{epoch}.pth'
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }
    torch.save(checkpoint, path)
    print(f'Checkpoint saved to {path}')

def test_sentence(sentence, model, tokenizer):
    model.eval()
    device = next(model.parameters()).device
    
    with torch.no_grad():
        inputs = tokenizer(sentence, return_tensors="pt", padding="max_length", truncation=True, max_length=100).to(device)
        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']
        
        latent_vector = model.encode(input_ids, attention_mask)
        generated_ids = model.generate_from_latent(latent_vector)
        decoded_sentence = tokenizer.decode(generated_ids[0].cpu().numpy(), skip_special_tokens=True)
        
        print("-" * 50)
        print(f"Original: {sentence}")
        print(f"Reconstructed: {decoded_sentence}")
        print("-" * 50)
        
        return latent_vector.cpu().numpy(), decoded_sentence 

# ==========================================
# Main Training Logic
# ==========================================
def main():
    # 1. Initialize Accelerator
    accelerator = Accelerator()
    
    # 2. Data Loading Pipeline
    # 2. Data Loading Pipeline
    if LOAD_SEQUENCES:
        if accelerator.is_main_process:
            print("Loading tokenized datasets from disk...")
        train_loader, test_loader = joblib.load(DATA_DIR + 'data_loaders.pkl')
        tokenizer = joblib.load(DATA_DIR + 'tokenizer.pkl')
    else:
        # FIX 1: Move tokenizer INSIDE the protective block!
        with accelerator.main_process_first():
            tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

            my_datasets = [
                {"path": "roneneldan/TinyStories", "name": None, "weight": 0.10},
                {"path": "Skylion007/openwebtext", "name": None, "weight": 0.15},
                {"path": "yelp_review_full", "name": None, "weight": 0.30},
                {"path": "HuggingFaceTB/cosmopedia", "name": "stories", "weight": 0.25},
                {"path": "wikitext", "name": "wikitext-103-raw-v1", "weight": 0.20}
            ]

            mixed_data = create_custom_dataset_mix(my_datasets, TOTAL_SENTENCES, accelerator)
            dataset_split = mixed_data.train_test_split(test_size=0.1, seed=42)
            train_data = dataset_split['train']
            test_data = dataset_split['test']

            if accelerator.is_main_process:
                print("Tokenizing datasets...")
                
            tokenized_train = train_data.map(lambda x: tokenize_function(tokenizer, x), batched=True, remove_columns=train_data.column_names)
            tokenized_test = test_data.map(lambda x: tokenize_function(tokenizer, x), batched=True, remove_columns=test_data.column_names)

        # (These happen for both processes, after they safely sync up)
        tokenized_train.set_format(type='torch', columns=['input_ids', 'attention_mask'])
        tokenized_test.set_format(type='torch', columns=['input_ids', 'attention_mask'])
            
        train_loader = DataLoader(
            tokenized_train, 
            batch_size=BATCH_SIZE, 
            shuffle=True
            # FIX 2: NO num_workers! Prevent the DDP thread deadlock.
        )
        test_loader = DataLoader(
            tokenized_test, 
            batch_size=BATCH_SIZE, 
            shuffle=False
            # NO num_workers!
        )

        if accelerator.is_main_process:
            print(f'Dataset creation successful, total batches: {len(train_loader) + len(test_loader)}')

        if SAVE_SEQUENCES and accelerator.is_main_process:
            joblib.dump((train_loader, test_loader), DATA_DIR + 'data_loaders.pkl')
            joblib.dump(tokenizer, DATA_DIR + 'tokenizer.pkl')

    VOCAB_SIZE = tokenizer.vocab_size

    # 3. Model, Optimizer, and Scheduler Setup
    model = TransformerAE(VOCAB_SIZE, EMBEDDING_DIM, NUM_HEADS, NUM_LAYERS, MAX_SENTENCE_LENGTH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    loss_func = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=tokenizer.pad_token_id)
    
    epoch = 1

    if LOAD_MODEL:
        if accelerator.is_main_process:
            print("Loading checkpoint...")
        
        # checkpoint = torch.load(f'{OUTPUT_DIR}models/{MODEL_NAME}{MODEL_SUFFIX_TO_LOAD}.pth', map_location='cpu')
        
        # model_state = checkpoint['model_state_dict']
        # if any(k.startswith('module.') for k in model_state.keys()):
        #     model_state = {k.replace('module.', ''): v for k, v in model_state.items()}
        
        # model.load_state_dict(model_state)
        
        # if 'optimizer_state_dict' in checkpoint:
        #     optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
        # if 'epoch' in checkpoint:
        #     epoch = checkpoint['epoch'] + 1

    # 4. Accelerate Prepare
    model, optimizer, train_loader, test_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, test_loader, scheduler
    )

    # 5. Training Loop
    train_hist, val_hist = [], []

    if TRAIN:
        if accelerator.is_main_process:
            print(f'Training starting...')
        
        while epoch < EPOCHS + 1:
            model.train()
            t_loss = 0
            num_batches = 0

            if accelerator.is_main_process:
                progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
            else:
                progress_bar = train_loader

            for batch in progress_bar:
                inputs = batch['input_ids']
                mask = batch['attention_mask']
                targets = batch['input_ids'][:, 1:]

                outputs = model(inputs, mask)
                loss = loss_func(outputs.reshape(-1, outputs.size(-1)), targets.reshape(-1))
                t_loss += loss.item()

                accelerator.backward(loss)
                
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_MAX_NORM)
                optimizer.step()
                optimizer.zero_grad()

                num_batches += 1
                
                if accelerator.is_main_process:
                    progress_bar.set_postfix({'training loss': t_loss / num_batches})

            avg_loss = t_loss / num_batches
            train_hist.append(avg_loss)
            scheduler.step(avg_loss)

            model.eval()
            v_loss = 0
            with torch.no_grad():
                for v_batch in test_loader:
                    v_inputs = v_batch['input_ids']
                    v_mask = v_batch['attention_mask']
                    v_targets = v_batch['input_ids'][:, 1:]

                    v_outputs = model(v_inputs, v_mask)
                    v_loss += loss_func(v_outputs.reshape(-1, v_outputs.size(-1)), v_targets.reshape(-1)).item()
            
            avg_val_loss = v_loss / len(test_loader)
            val_hist.append(avg_val_loss)
            
            if accelerator.is_main_process:
                plot_history(train_hist, val_hist, epoch)
                print(f"Epoch {epoch}/{EPOCHS} - Loss: {avg_loss:.4f} - LR: {optimizer.param_groups[0]['lr']:.6f}")
                
                unwrapped_model = accelerator.unwrap_model(model)
                test_sentence("The cat sat on the mat.", unwrapped_model, tokenizer)
                
                if (epoch) % 5 == 0:
                    save_model(unwrapped_model, optimizer, epoch=epoch)
            
            accelerator.wait_for_everyone()
            epoch += 1

        if accelerator.is_main_process:
            print("Training complete!")

if __name__ == "__main__":
    main()