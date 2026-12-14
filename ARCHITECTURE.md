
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

## 9. Training Objective
Cross-entropy loss measures next-token prediction error.
