"""Part 3: training.

The three functions at the top are unit-tested. The training script below them is yours to write and organize as
you like (here, in a notebook, or in other files); the grader only sees the checkpoints it produces, saved with
alien.checkpoint.save_checkpoint.
"""

import argparse
import json
import os
import time

import torch

from .checkpoint import save_checkpoint
from .data import build_vocabulary, encode, find_codon_length, load_split
from .model import ModelConfig, TransformerLM, count_parameters


def get_batch(data: torch.Tensor, batch_size: int, generator: torch.Generator | None = None):
    """A batch of batch_size sequences drawn at random (with replacement) from the rows of data, of shape (N, T).
    Returns (x, y), each of shape (batch_size, T - 1): x is the sequence without its last codon, y without its
    first codon, so that y[:, t] is the codon that follows x[:, t]. Use `generator` for the random draw."""
    indices = torch.randint(low=0, high=len(data), size=(batch_size,), generator=generator)
    selected_rows = data[indices]
    x = selected_rows[:,:-1]
    y = selected_rows[:,1:]
    return (x, y)


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy loss, for logits of shape (N, V) and targets of shape (N,) (token ids).
    Do not use F.cross_entropy or F.log_softmax. It must be stable for large logits."""
    z_max = logits.max(dim=-1).values
    z_gt = logits[torch.arange(logits.shape[0], device=logits.device),targets]
    log = torch.log(torch.exp(logits-z_max.unsqueeze(-1)).sum(dim=-1))
    mce = torch.mean(z_max-z_gt+log)
    return mce

def amino_acid_accuracy(logits: torch.Tensor, targets: torch.Tensor, amino_acid_of: torch.Tensor) -> float:
    """Accuracy at the level of amino acids, for logits of shape (N, V) and targets of shape (N,).

    amino_acid_of[i] is the amino acid (an integer from 0 to A - 1) of codon i. The probability of an amino acid is
    the sum of the probabilities (softmax of the logits) of its codons. A prediction is correct when the most
    probable amino acid is the amino acid of the target codon."""

    amino_acid_gt = amino_acid_of[targets]
    probs = torch.softmax(logits, dim=-1)
    A = amino_acid_of.max().item() + 1
    N = len(targets)
    amino_acid_probs = torch.zeros(N, A)

    index = amino_acid_of.unsqueeze(0).expand(N,-1)
    amino_acid_probs.scatter_add_(1, index, probs)
    predictions = amino_acid_probs.argmax(dim=-1)
    accuracy = torch.mean((predictions==amino_acid_gt).float())
    return accuracy

# Write your training script here (see Part 3 of the handout).
    if __name__ == "__main__":
