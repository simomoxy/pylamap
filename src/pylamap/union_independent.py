import numpy as np
import numba as nb


@nb.njit
def prod_numba(arr):
    """Compute the product of an array using a loop (Numba-compatible)."""
    result = 1.0
    for val in arr:
        result *= val
    return result


@nb.njit
def factorial_numba(n):
    """Compute factorial iteratively (Numba-compatible)."""
    if n == 0 or n == 1:
        return 1
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result


@nb.njit
def generate_combinations(n, k):
    """Generate combinations of k elements from n indices without using recursion or itertools."""
    if k < 0 or k > n:
        return np.empty((k, 0), dtype=np.int64)

    if k == 0:
        return np.empty((0, 1), dtype=np.int64)

    # Compute number of combinations
    num_combs = factorial_numba(n) // (factorial_numba(k) * factorial_numba(n - k))
    combs = np.empty((k, num_combs), dtype=np.int64)

    # Generate combinations iteratively
    indices = np.arange(k)
    count = 0
    while count < num_combs:
        combs[:, count] = indices
        count += 1
        for i in range(k - 1, -1, -1):
            if indices[i] != i + n - k:
                break
        else:
            break
        indices[i] += 1
        for j in range(i + 1, k):
            indices[j] = indices[j - 1] + 1

    return combs


@nb.njit
def union_independent_with(probs):
    """
    Compute the union probability of independent events quickly:
    P(A ∪ B ∪ ... ∪ N) = 1 - ∏(1 - p_i)
    """
    product = 1.0
    for i in range(probs.shape[0]):
        product *= (1.0 - probs[i])
    return 1.0 - product


@nb.njit
def union_independent_ie(probs):
    """
    Inclusion-exclusion union: Σ(-1)^(k+1) * e_k for k=1..K.

    Uses O(K²) elementary symmetric polynomial DP — same numerical evaluation
    path as R's unionIndependent().  Mathematically equivalent to
    union_independent_with() but accumulates differently in floating point,
    which is the only difference between R and Python LAMAP outputs.
    """
    K = probs.shape[0]
    if K == 0:
        return 0.0
    if K == 1:
        return probs[0]

    # Build elementary symmetric polynomials:
    #   e[k] = sum of all products of k-element subsets of probs
    e = np.zeros(K + 1, dtype=np.float64)
    e[0] = 1.0
    for i in range(K):
        p = probs[i]
        # Reverse order so we only use un-updated values (standard 0/1-knapsack)
        for j in range(min(i + 1, K), 0, -1):
            e[j] += e[j - 1] * p

    # Inclusion-exclusion: Σ(-1)^(k+1) * e[k]
    result = 0.0
    for k in range(1, K + 1):
        if k % 2 == 1:
            result += e[k]
        else:
            result -= e[k]
    return result


@nb.njit
def union_independent_with_log_space(log_probs):
    """
    Fast computation of union probability from log-probabilities
    assuming independence, in log-space.
    """
    log_product_none = 0.0
    for i in range(log_probs.shape[0]):
        p = np.exp(log_probs[i])
        log_product_none += np.log(1.0 - p)

    # Probability that at least one occurs = 1 - product(1 - p)
    return 1.0 - np.exp(log_product_none)
