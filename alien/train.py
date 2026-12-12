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

@torch.no_grad()
def evaluate(model:TransformerLM, data:torch.tensor, batch_size:int, device:torch.device):
    
    model.eval()

    total_loss = 0
    total_correct = 0
    total_tokens = 0

    for batch in data.split(batch_size):
        batch = batch.to(device)
        x = batch[:,:-1]
        y = batch[:,1:]
        logits = model(x)
        # let's eliminate the prediction of the second token 
        logits = logits[:,1:]
        y = y[:,1:]

        preds = logits.argmax(dim=-1)
        n_tokens = preds.numel()
        total_tokens += n_tokens

        loss = cross_entropy(logits.flatten(0,1), y.flatten())
        total_loss += loss * n_tokens

        correct = (preds == y).sum().item()
        total_correct += correct

    return total_loss/total_tokens, total_correct/total_tokens


# Write your training script here (see Part 3 of the handout).
if __name__ == "__main__":
    # DATA
    train = load_split("train")
    valid = load_split("valid")
    codon_length = find_codon_length(train)
    vocab = build_vocabulary(train, codon_length)   # I suppose valid has the same vocabulary
    train_token_ids = encode(train, vocab, codon_length)
    valid_token_ids = encode(valid, vocab, codon_length)

    cfg = ModelConfig(vocab_size=len(vocab))
    model = TransformerLM(cfg)

    # MODEL
    model = TransformerLM(cfg)
    assert count_parameters(model) <= 1_000_000

    V = len(vocab)

    train_pairs = (
        train_token_ids[:, :-2] * V
        + train_token_ids[:, 1:-1]
    )

    valid_pairs = (
        valid_token_ids[:, :-2] * V
        + valid_token_ids[:, 1:-1]
    )

    seen = torch.isin(
        valid_pairs.flatten(),
        train_pairs.unique()
    )

    print("Train unique pairs:", train_pairs.unique().numel())
    print("Valid unique pairs:", valid_pairs.unique().numel())
    print("Context overlap:", seen.float().mean().item())

    # PARAMS
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--weight_decay", type=float, default=1)

    args = parser.parse_args()

    # GENERATOR AND SEED
    generator = torch.Generator().manual_seed(42)

    # OPTIMIZER AND SCHEDULER
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr*0.1)

    # TRAINING LOOP
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    best_val_loss = float("inf")

    # for debugging
    #device = torch.device("cpu")
    
    print(device)

    model.to(device)
    model.train()

    indices = torch.randperm(
        len(train_token_ids), generator=generator
    )[:3000]
    train_eval_token_ids = train_token_ids[indices]

    for step in range(1,args.steps+1):
        x, y = get_batch(train_token_ids, args.batch_size, generator=generator)
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        # let's eliminate the prediction of the second token 
        logits = logits[:,1:]
        y = y[:,1:]

        loss = cross_entropy(logits.flatten(0,1), y.flatten())
        loss.backward()

        optimizer.step()
        scheduler.step()

        if step % 100 == 0 or (step<300 and step%25==0):
            train_loss, train_acc = evaluate(
                model, train_eval_token_ids, args.batch_size, device
            )

            val_loss, val_acc = evaluate(
                model, valid_token_ids, args.batch_size, device
            )

            print(
                f"Step {step} | "
                f"Train loss: {train_loss:.4f} | "
                f"Train acc: {train_acc:.2%} | "
                f"Valid loss: {val_loss:.4f} | "
                f"Valid acc: {val_acc:.2%}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss

                save_checkpoint(
                    model, "checkpoints/best", step, vocab
                )

            model.train()


