
import os
import torch
from tokenizers import Tokenizer
from model import GPTLanguageModel

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_PATH = os.path.join(
    PROJECT_DIR, "best_gpt_checkpoint.pth"
)

device = "cuda" if torch.cuda.is_available() else "cpu"

try:
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )
except TypeError:
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device
    )

config = checkpoint["config"]

model = GPTLanguageModel(**config).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

tokenizer = Tokenizer.from_file(
    os.path.join(PROJECT_DIR, "tokenizer.json")
)

prompt = input("Enter your prompt: ")

if not prompt.strip():
    prompt = "ROMEO: "

input_ids = tokenizer.encode(prompt).ids

context = torch.tensor(
    [input_ids],
    dtype=torch.long,
    device=device
)

generated = model.generate(
    context,
    max_new_tokens=300,
    temperature=0.8,
    top_k=40
)

print("\nGenerated text:\n")
print(tokenizer.decode(generated[0].tolist()))
