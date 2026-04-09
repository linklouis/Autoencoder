import torch
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt
import joblib
from accelerate import Accelerator
from transformers import AutoTokenizer

# -- Config --
EMBEDDING_DIM = 256 
NUM_HEADS = 8       
NUM_LAYERS = 2      
LATENT_SIZE = 320   
MAX_SENTENCE_LENGTH = 100   

EPOCHS = 500
LEARNING_RATE = 0.0009
DROPOUT = 0.3
GRAD_CLIP_MAX_NORM = 1.0

OUTPUT_DIR = 'output/'
DATA_DIR = 'data/'
MODEL_NAME = 'transformer_ae-bert'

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
        return self.to_latent(sum_embeddings / num_words)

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

def save_model(model, optimizer, epoch, path=f"{MODEL_NAME}.pth"):
    path = f'{OUTPUT_DIR}models/{path.split(".pth")[0]}_epoch_{epoch}.pth'
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }
    torch.save(checkpoint, path)

def main():
    # 1. Initialize Accelerator FIRST
    accelerator = Accelerator()

    if accelerator.is_main_process:
        print("Loading data from disk...")

    train_loader, test_loader = joblib.load(DATA_DIR + 'data_loaders.pkl')
    tokenizer = joblib.load(DATA_DIR + 'tokenizer.pkl')
    VOCAB_SIZE = tokenizer.vocab_size

    model = TransformerAE(VOCAB_SIZE, EMBEDDING_DIM, NUM_HEADS, NUM_LAYERS, MAX_SENTENCE_LENGTH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    loss_func = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=tokenizer.pad_token_id)

    # 2. Let accelerate wrap everything
    model, optimizer, train_loader, test_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, test_loader, scheduler
    )

    train_hist, val_hist = [], []

    if accelerator.is_main_process:
        print(f'Training starting...')

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t_loss = 0
        num_batches = 0

        # Only GPU 0 prints the progress bar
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

        # Validation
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

        # GATE ALL VISUALS AND SAVES TO THE MAIN PROCESS
        if accelerator.is_main_process:
            print(f"Epoch {epoch}/{EPOCHS} - Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

            if (epoch) % 5 == 0:
                unwrapped_model = accelerator.unwrap_model(model)
                save_model(unwrapped_model, optimizer, epoch=epoch)

                plt.figure()
                plt.plot(train_hist, label='Train Loss')
                plt.plot(val_hist, label='Val Loss')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.legend()
                plt.savefig(f'{OUTPUT_DIR}progress/loss_{epoch}.png')
                plt.close()

        # Crucial: Force GPU 1 to wait for GPU 0
        accelerator.wait_for_everyone()

if __name__ == "__main__":
    main()
