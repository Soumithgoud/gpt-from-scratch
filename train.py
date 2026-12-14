
import os
import json
import urllib.request
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import GPTLanguageModel

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(PROJECT_DIR, "input.txt")
TOKENIZER_PATH = os.path.join(PROJECT_DIR, "tokenizer.json")

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

if not os.path.exists(DATA_PATH):
    print("Downloading Tiny Shakespeare dataset...")
    urllib.request.urlretrieve(URL, DATA_PATH)

tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

with open(DATA_PATH, "r", encoding="utf-8") as file:
    text = file.read()

encoded = tokenizer.encode(text).ids
data = torch.tensor(encoded, dtype=torch.long)

split = int(0.9 * len(data))
train_data = data[:split]
val_data = data[split:]

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

config = {
    "vocab_size": tokenizer.get_vocab_size(),
    "embedding_dim": 128,
    "num_heads": 4,
    "num_layers": 4,
    "block_size": 128,
    "dropout": 0.1
}

batch_size = 32
max_iters = 3000
eval_interval = 300
eval_iters = 30
learning_rate = 0.0003

def get_batch(source):
    ix = torch.randint(
        len(source) - config["block_size"] - 1,
        (batch_size,)
    )

    x = torch.stack([
        source[i:i + config["block_size"]] for i in ix
    ])

    y = torch.stack([
        source[i + 1:i + config["block_size"] + 1] for i in ix
    ])

    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(model):
    model.eval()
    results = {}

    for name, source in [
        ("train", train_data),
        ("val", val_data)
    ]:
        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):
            xb, yb = get_batch(source)
            _, loss = model(xb, yb)
            losses[k] = loss.item()

        results[name] = losses.mean().item()

    model.train()
    return results

model = GPTLanguageModel(**config).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=max_iters,
    eta_min=0.00003
)

best_val_loss = float("inf")
history = []

for step in range(max_iters):

    xb, yb = get_batch(train_data)

    _, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()
    scheduler.step()

    if step % eval_interval == 0 or step == max_iters - 1:

        losses = estimate_loss(model)

        record = {
            "step": step,
            "train_loss": losses["train"],
            "val_loss": losses["val"]
        }

        history.append(record)

        print(
            f"Step {step}: "
            f"Train Loss {losses['train']:.4f} | "
            f"Validation Loss {losses['val']:.4f}"
        )

        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]

            torch.save({
                "model_state_dict": model.state_dict(),
                "config": config,
                "step": step,
                "best_val_loss": best_val_loss
            }, os.path.join(PROJECT_DIR, "best_gpt_checkpoint.pth"))

torch.save({
    "model_state_dict": model.state_dict(),
    "config": config,
    "step": max_iters - 1,
    "best_val_loss": best_val_loss
}, os.path.join(PROJECT_DIR, "final_gpt_checkpoint.pth"))

with open(os.path.join(PROJECT_DIR, "training_history.json"), "w") as file:
    json.dump(history, file, indent=4)

print("Training completed.")
print("Best validation loss:", best_val_loss)
