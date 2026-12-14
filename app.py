
import streamlit as st
import torch
from tokenizers import Tokenizer
from model import GPTLanguageModel

st.set_page_config(
    page_title="GPT From Scratch",
    page_icon="🤖",
    layout="centered"
)

@st.cache_resource
def load_model():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = Tokenizer.from_file("tokenizer.json")

    checkpoint = torch.load(
        "best_gpt_checkpoint.pth",
        map_location=device,
        weights_only=False
    )

    model = GPTLanguageModel(**checkpoint["config"]).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, tokenizer, device


st.title("🤖 GPT From Scratch")
st.caption("A Decoder-Only Transformer Language Model")

model, tokenizer, device = load_model()

st.success(f"Model loaded successfully on {device.upper()}")

prompt = st.text_area(
    "Enter your prompt",
    value="ROMEO:",
    height=120
)

temperature = st.slider(
    "Temperature",
    0.1, 1.5, 0.8
)

max_tokens = st.slider(
    "Maximum generated tokens",
    50, 300, 150
)

top_k = st.slider(
    "Top K",
    1, 100, 40
)

if st.button("Generate Text", type="primary"):

    if not prompt.strip():
        st.warning("Please enter a prompt.")

    else:
        device = next(model.parameters()).device

        encoded = tokenizer.encode(prompt).ids

        context = torch.tensor(
            [encoded],
            dtype=torch.long,
            device=device
        )

        with torch.inference_mode():

            generated = model.generate(
                context,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k
            )

        output = tokenizer.decode(generated[0].tolist())

        st.subheader("Generated Output")
        st.write(output)
