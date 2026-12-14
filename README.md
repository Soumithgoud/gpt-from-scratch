# GPT From Scratch – Decoder-Only Transformer

https://gpt-from-scratch-tg7ypkp7edfswsmqtfvfvq.streamlit.app/

An educational GPT-style language model built from scratch using Python and PyTorch.

## Project Overview

This project implements a decoder-only Transformer language model trained on the Tiny Shakespeare dataset. It uses Byte Pair Encoding (BPE) tokenization and generates Shakespeare-style text.

## Architecture

- Decoder-only Transformer
- Causal self-attention
- Multi-head attention
- Feed-forward neural networks
- Token and positional embeddings
- Layer normalization
- BPE tokenizer

## Model Configuration

| Parameter | Value |
|---|---:|
| Vocabulary size | 1,000 |
| Embedding dimension | 128 |
| Attention heads | 4 |
| Transformer layers | 4 |
| Context length | 128 |
| Dropout | 0.1 |

## Technologies

- Python
- PyTorch
- Hugging Face Tokenizers
- Streamlit
- Google Colab

## Features

- Custom GPT architecture
- Text generation from user prompts
- Adjustable temperature
- Top-K sampling
- Adjustable generation length
- Interactive web interface

## Project Structure

```text
gpt-from-scratch/
├── app.py
├── model.py
├── train.py
├── generate.py
├── tokenizer.json
├── model_report.json
├── training_history.json
├── ARCHITECTURE.md
├── RESULTS.md
├── requirements.txt
└── README.md
```

## Running Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

Place the trained checkpoint `best_gpt_checkpoint.pth` in the project directory before launching the application.

## Learning Objectives

This project demonstrates practical understanding of Transformer architecture, tokenization, causal attention, model training, and autoregressive text generation.

## Limitations

This is a small educational language model, not a production-grade conversational AI system. Generated text may contain spelling and grammatical errors.

## Author

Soumith Goud
