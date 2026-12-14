
# GPT From Scratch – Decoder-Only Transformer

A small GPT-style language model implemented using PyTorch and trained
on the Tiny Shakespeare dataset.

## Features

- Byte Pair Encoding tokenizer
- Token and positional embeddings
- Multi-head causal self-attention
- Transformer decoder blocks
- Feed-forward neural networks
- Residual connections
- Layer normalization
- AdamW optimization
- Learning-rate scheduling
- Gradient clipping
- Validation loss and perplexity evaluation
- Temperature and Top-K text generation

## Model Architecture

Input Tokens
    ↓
Token + Positional Embeddings
    ↓
Transformer Decoder Blocks
    ↓
Layer Normalization
    ↓
Linear Language Modeling Head
    ↓
Next Token Prediction

## Technology Stack

- Python
- PyTorch
- Hugging Face Tokenizers
- Google Colab
- Matplotlib

## Dataset

Tiny Shakespeare:
https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

## Run Locally

Install dependencies:

pip install -r requirements.txt

Train:

python train.py

Generate:

python generate.py

## Evaluation

See model_report.json and RESULTS.md for actual measured results.

## Project Scope

This is an educational, small-scale GPT-style language model.
It is not a production ChatGPT replacement.
