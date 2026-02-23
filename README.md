# gpt-c

A character-level GPT implemented from scratch in C. No dependencies beyond the C standard library and `libm`.

## What it does

Trains a small transformer language model on a plain-text file, one character at a time, then generates new text samples from the learned distribution.

The full training and inference loop is in a single file — `gpt.c` — including:

- XORShift64 PRNG + Box-Muller sampling
- Character-level tokenizer with a BOS token
- Multi-head self-attention with a KV cache
- RMS normalization and squared ReLU MLP
- Manual forward and backward pass (no autograd)
- Adam optimizer with cosine learning rate decay
- Temperature-scaled sampling at inference

## Architecture

| Hyperparameter | Value |
|---|---|
| Embedding dim | 64 |
| Attention heads | 4 |
| Layers | 2 |
| Context length | 32 tokens |
| MLP hidden dim | 256 |
| Training steps | 5000 |

## Usage

Provide a plain-text file named `input.txt` in the same directory, then:

```bash
gcc -O2 -o gpt gpt.c -lm
./gpt
```

Training progress is printed each step. After training, 20 generated samples are printed.

## Input data

`input.txt` contains 85,000 short lines of text used as the training corpus.
