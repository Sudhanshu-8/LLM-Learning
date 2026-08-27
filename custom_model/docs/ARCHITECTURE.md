# Architecture

## Purpose

This project is an educational, fully local chatbot whose model parameters
begin as random values. It does not download or fine-tune pretrained model
weights.

## Components

```text
data/training_data.jsonl
          |
          v
      train.py
          |
          v
checkpoints/chatbot.pt
          |
          v
inference.py <---- app.py ----> database.py ----> data/chats.db
          |
          v
       model.py
```

- `model.py` defines the tokenizer, Transformer, and sampling logic.
- `train.py` validates JSONL data, creates batches, trains, evaluates, and
  saves the best checkpoint.
- `inference.py` loads the checkpoint and streams generated UTF-8 text.
- `database.py` stores chat sessions in SQLite.
- `app.py` contains the entire Streamlit frontend, including CSS and browser
  clipboard code.

## Tokenization

The vocabulary contains six control tokens and all 256 possible byte values.
This fixed byte tokenizer:

- supports arbitrary UTF-8 input;
- has no downloaded or pretrained vocabulary;
- never produces an unknown token;
- uses more sequence positions than a learned subword tokenizer.

## Training Objective

Each JSONL record contains ordered role messages. The final assistant response
is the target. Earlier system and user content provides context, while its
labels are masked with `-100`, so cross-entropy loss is calculated only for
the final assistant answer.

## Model

The network is a decoder-only causal Transformer with:

- learned byte-token embeddings;
- learned position embeddings;
- pre-normalized masked self-attention blocks;
- GELU feed-forward layers;
- tied input and output embeddings.

The `tiny` preset is the default for laptop training. The `small` preset adds
capacity but needs more memory, data, and time.

## Privacy

Training, checkpoints, inference, and SQLite storage are local. The source
contains no HTTP client and no model-hub integration.
