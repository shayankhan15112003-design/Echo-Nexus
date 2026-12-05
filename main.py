
import torch
import torch.nn as nn
import torch.optim as optim

from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split


# ==========================================
# 1. LOAD DATASET
# ==========================================

with open("nexustraining.txt", "r", encoding="utf-8") as data:
    all_data = data.read()

corpus = [
    line.strip()
    for line in all_data.split("\n")
    if line.strip()
]

if not corpus:
    raise ValueError("Your training dataset is empty!")
print("Dataset loaded!")

# ==========================================
# 2. TRAIN BPE TOKENIZER
# ==========================================

tokenizer = Tokenizer(
    models.BPE(unk_token="[UNK]")
)

trainer = trainers.BpeTrainer(
    vocab_size=1000,
    special_tokens=["[UNK]", "[PAD]", "[BOS]", "[EOS]"]
)

tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

tokenizer.train_from_iterator(corpus, trainer)
print("Tokenizer trained!")
max_length = 128

pad_id = tokenizer.token_to_id("[PAD]")

tokenizer.enable_padding(
    pad_id=pad_id,
    pad_token="[PAD]",
    length=max_length
)

tokenizer.enable_truncation(
    max_length=max_length
)

tokenizer.save("nexus_tokenizer.json")


# ==========================================
# 3. ENCODE DATASET
# ==========================================

encoded_sentences = []

for sentence in corpus:
    token_ids = tokenizer.encode(sentence).ids
    print("Dataset encoded!")
    encoded_sentences.append(token_ids)

input_tensor = torch.tensor(
    encoded_sentences,
    dtype=torch.long
)


# ==========================================
# 4. CREATE INPUTS AND TARGETS
# ==========================================

inputs = input_tensor[:, :-1]
targets = input_tensor[:, 1:]


# ==========================================
# 5. SPLIT DATASET
# ==========================================

X_train, X_test, Y_train, Y_test = train_test_split(
    inputs,
    targets,
    test_size=0.2,
    random_state=42
)


# ==========================================
# 6. CREATE DATA LOADERS
# ==========================================

train_dataset = TensorDataset(X_train, Y_train)
test_dataset = TensorDataset(X_test, Y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False
)


# ==========================================
# 7. BUILD NEXUS NETWORK
# ==========================================

class NexusNetwork(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=64,
        max_length=128
    ):
        super().__init__()

        self.embedding_layer = nn.Embedding(
            vocab_size,
            embed_dim
        )

        self.positional_layer = nn.Embedding(
            max_length,
            embed_dim
        )

        transformer_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=256,
            batch_first=True,
            activation="relu"
        )

        self.transformer_stack = nn.TransformerEncoder(
            transformer_layer,
            num_layers=2
        )

        self.outputs = nn.Linear(
            embed_dim,
            vocab_size
        )

    def forward(self, x):

        batch_size, seq_len = x.shape

        positions = torch.arange(
            seq_len,
            device=x.device
        ).unsqueeze(0).expand(batch_size, seq_len)

        tok_embeds = self.embedding_layer(x)

        pos_embeds = self.positional_layer(positions)

        embeddings = tok_embeds + pos_embeds

        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            seq_len,
            device=x.device
        )

        transformer_out = self.transformer_stack(
            embeddings,
            mask=causal_mask
        )

        logits = self.outputs(transformer_out)

        return logits


# ==========================================
# 8. DEVICE CONFIGURATION
# ==========================================

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


# ==========================================
# 9. INITIALIZE MODEL
# ==========================================

vocab_size = tokenizer.get_vocab_size()

model = NexusNetwork(
    vocab_size=vocab_size,
    embed_dim=64,
    max_length=max_length
).to(device)
print("Nexus model initialized!")
criterion = nn.CrossEntropyLoss(
    ignore_index=pad_id
)

optimizer = optim.AdamW(
    model.parameters(),
    lr=3e-4
)


# ==========================================
# 10. TRAINING LOOP
# ==========================================

epochs = 1
print("Starting training...")
for epoch in range(epochs):

    model.train()

    epoch_loss = 0

    for batch_inputs, batch_targets in train_loader:

        batch_inputs = batch_inputs.to(device)
        batch_targets = batch_targets.to(device)

        optimizer.zero_grad()

        predictions = model(batch_inputs)

        flattened_predictions = predictions.reshape(
            -1,
            predictions.size(-1)
        )

        flattened_targets = batch_targets.reshape(-1)

        loss = criterion(
            flattened_predictions,
            flattened_targets
        )

        loss.backward()

        optimizer.step()

        epoch_loss += loss.item()

    if (epoch + 1) % 1 == 0:

        average_loss = epoch_loss / len(train_loader)

        print(
    f"Epoch {epoch + 1}/{epochs} | "
    f"Loss: {average_loss:.4f}",
    flush=True
)


# ==========================================
# 11. SAVE TRAINED MODEL
# ==========================================

torch.save(
    model.state_dict(),
    "nexus_model.pth"
)

print("\nNexus model saved successfully!")


# ==========================================
# 12. TEXT GENERATION
# ==========================================

model.eval()

prompt = input("\nEnter a prompt: ")

encoded = tokenizer.encode(prompt)

prompt_ids = encoded.ids.copy()

# Remove trailing padding tokens.
while prompt_ids and prompt_ids[-1] == pad_id:
    prompt_ids.pop()

if not prompt_ids:
    raise ValueError("Please enter a non-empty prompt.")

input_ids = torch.tensor(
    [prompt_ids],
    dtype=torch.long,
    device=device
)

with torch.no_grad():

    generation_length = min(
        50,
        max_length - input_ids.size(1)
    )

    for _ in range(generation_length):

        predictions = model(input_ids)

        next_token_logits = predictions[:, -1, :]

        next_token = torch.argmax(
            next_token_logits,
            dim=-1
        )

        input_ids = torch.cat(
            [input_ids, next_token.unsqueeze(0)],
            dim=1
        )

generated_text = tokenizer.decode(
    input_ids[0].tolist()
)

print("\nNEXUS:", generated_text)
