
# GPT Architecture

## 1. Tokenization
Text is converted into token IDs using Byte Pair Encoding.

## 2. Embeddings
Token embeddings and positional embeddings represent input tokens
and their sequence positions.

## 3. Causal Self-Attention
Each token attends to previous tokens without accessing future tokens.

## 4. Multi-Head Attention
Multiple attention heads learn different contextual relationships.

## 5. Feed-Forward Network
A neural network transforms the representations after attention.

## 6. Residual Connections
Residual paths help information and gradients flow through the model.

## 7. Layer Normalization
Layer normalization stabilizes model training.

## 8. Language Modeling Head
The final linear layer predicts scores for the next token.

# High-Level Design (HLD)

The system accepts a user prompt through Streamlit, converts it into tokens using BPE tokenization, processes it through the trained GPT model, and displays the generated text.

```mermaid
flowchart TD
    A[User] --> B[Streamlit Interface]
    B --> C[Input Prompt]
    C --> D[BPE Tokenizer]
    D --> E[GPT Language Model]
    E --> F[Generated Tokens]
    F --> G[Tokenizer Decoder]
    G --> H[Generated Text]
    H --> B
```

# Low-Level Design (LLD)

The model internally processes tokens through embeddings, Transformer blocks, attention mechanisms, and a language model output layer.

```mermaid
flowchart TD
    A[Input Text] --> B[BPE Tokenization]
    B --> C[Token IDs]
    C --> D[Token Embeddings]
    D --> E[Positional Embeddings]
    E --> F[Transformer Blocks]
    F --> G[Causal Self-Attention]
    G --> H[Feed Forward Network]
    H --> I[Layer Normalization]
    I --> J[Language Model Head]
    J --> K[Next Token Prediction]
    K --> L[Generated Text]
```

## 9. Training Objective
Cross-entropy loss measures next-token prediction error.
