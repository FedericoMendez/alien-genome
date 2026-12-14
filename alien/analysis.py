"""Parts 4 and 6: reading the trained models.

All functions take and return numpy arrays (use tensor.detach().cpu().numpy() to convert a tensor).
"""

import numpy as np


def find_synonyms(vectors: np.ndarray) -> list[tuple[int, int]]:
    """Pairs of rows that are each other's most similar row, by cosine similarity after subtracting the mean row.

    vectors has shape (n, d), with one row per codon (for example rows of the embedding matrix). Returns the
    sorted list of pairs (i, j) with i < j such that j is the most similar row to i and i is the most similar row
    to j (a row is never compared with itself)."""
    centered = vectors - vectors.mean(axis=0, keepdims=True)
    normalized = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-6)
    similarities = normalized @ normalized.T
    np.fill_diagonal(similarities, -np.inf)
    n = similarities.shape[0]
    pairs = []
    for i in range(n):
        for j in range(i+1,n):
            if similarities[i].argmax() == j and similarities[j].argmax() == i:
                pairs.append((i,j))

    return pairs


def fourier_energy(rows: np.ndarray) -> np.ndarray:
    """Share of the energy of each frequency k = 1 .. (p-1)/2, for rows of shape (p, d) given in their order
    x = 0 .. p-1 (p odd).

    Subtract the mean row, then compute F[k] = sum_x rows[x] exp(-2 i pi k x / p), a vector of d complex numbers.
    The energy of frequency k is |F[k]|^2 + |F[p-k]|^2, summed over the d dimensions (k and p - k describe the
    same circle). Returns the (p-1)/2 energies divided by their sum."""
    rows = rows - rows.mean(axis=0)
    F = np.fft.rfft(rows, axis=0)
    energy = 2 * np.sum(np.abs(F[1:])**2, axis=1)

    return energy / energy.sum()


def find_rule(sequences: np.ndarray, p: int) -> tuple[int, int, int]:
    """The coefficients (a, b, c), each in 0 .. p-1, of the rule x_t = (a x_{t-1} + b x_{t-2} + c) mod p that every
    sequence follows. sequences has shape (n, T) and holds integers mod p. You may assume that the rule exists and
    is unique."""
    M = np.column_stack([
        sequences[:, 1:-1].ravel(),
        sequences[:, :-2].ravel(),
        np.ones(sequences[:, 2:].size, dtype=int),
        sequences[:, 2:].ravel()
    ]) % p

    for j in range(3):
        i = j + np.flatnonzero(M[j:, j])[0]
        M[[j, i]] = M[[i, j]]
        M[j] = M[j] * pow(int(M[j, j]), -1, p) % p
        factors = M[:, j].copy()
        factors[j] = 0
        M = (M - factors[:, None] * M[j]) % p

    return tuple(map(int, M[:3, -1]))
