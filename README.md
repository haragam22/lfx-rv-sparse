# RV-Sparse: Sparse Matrix-Vector Multiplication in C

## Overview

This is my solution to the RV-Sparse coding challenge. The task was to implement `sparse_multiply` — a function that compresses a dense matrix into **CSR (Compressed Sparse Row)** format and uses it to compute the matrix-vector product `y = A * x`, without performing any dynamic memory allocation inside the function itself.

---

## What is CSR Format?

A sparse matrix is one where most elements are zero. Storing and computing with all those zeros wastes both memory and time. CSR eliminates that waste by storing only the non-zero values.

It uses three arrays:

| Array | Length | What it stores |
|---|---|---|
| `values` | nnz | The non-zero elements, row by row |
| `col_indices` | nnz | The column index of each non-zero |
| `row_ptrs` | rows + 1 | Where each row starts in `values` |

Where `nnz` = total number of non-zero elements.

### Worked Example

Take this 3×3 matrix:

```
A = [ 5.0   0    0  ]
    [ 0     3.0  0  ]
    [ 1.0   0    2.0]
```

After CSR compression:

```
values      = [5.0, 3.0, 1.0, 2.0]
col_indices = [0,   1,   0,   2  ]
row_ptrs    = [0,   1,   2,   4  ]
```

Reading this: row 0 starts at index 0 and has 1 non-zero (5.0 at column 0). Row 1 starts at index 1 and has 1 non-zero (3.0 at column 1). Row 2 starts at index 2 and has 2 non-zeros (1.0 at column 0, 2.0 at column 2).

`row_ptrs[i+1] - row_ptrs[i]` always gives the non-zero count for row `i`.

---

## Implementation

The function runs in two phases:

### Phase 1 — Build CSR

Scan `A` in row-major order. For each non-zero element, store its value and column index, and record where each row starts in `row_ptrs`.

```c
int nnz = 0;
for (int i = 0; i < rows; i++) {
    row_ptrs[i] = nnz;
    for (int j = 0; j < cols; j++) {
        double val = A[i * cols + j];
        if (val != 0.0) {
            values[nnz]      = val;
            col_indices[nnz] = j;
            nnz++;
        }
    }
}
row_ptrs[rows] = nnz;
*out_nnz = nnz;
```

### Phase 2 — Sparse Matrix-Vector Multiply (SpMV)

For each row, walk only its non-zeros using `row_ptrs` as bounds. Use `col_indices[k]` to pick the right element from `x`.

```c
for (int i = 0; i < rows; i++) {
    double sum = 0.0;
    for (int k = row_ptrs[i]; k < row_ptrs[i + 1]; k++) {
        sum += values[k] * x[col_indices[k]];
    }
    y[i] = sum;
}
```

---

## Why No Dynamic Memory Allocation?

The constraint says `sparse_multiply` must perform **zero dynamic memory allocation**. This is a common requirement in performance-critical and embedded systems where:

- `malloc` has unpredictable latency
- Heap fragmentation is a real concern
- Memory budgets are fixed at compile/init time

The solution: the caller pre-allocates all needed buffers and passes them in as parameters. The function treats them as its workspace and writes directly into them. No `malloc`, `calloc`, or `free` anywhere inside the function.

---

## Complexity

| | Naive MatVec | CSR SpMV |
|---|---|---|
| Time | O(rows × cols) | O(nnz) |
| Memory touched | All elements | Only non-zeros |

For a matrix with 10% density, CSR SpMV does **10× fewer multiply-add operations** than the naive approach.

---

## How to Build and Run

```bash
gcc -lm -o run challenge.c
./run
```

Expected output:

```
Iter  0 [ 23x 31, density=0.21, nnz=  42]: PASS (Max error: 0.00e+00)
...
All tests passed! (100/100 iterations passed)
```

The test harness runs 100 iterations with random matrices of varying sizes (5–45) and densities (5%–40%), comparing output against a brute-force reference using mixed absolute/relative tolerance of `1e-7`.

---

## Files

```
challenge.c   — Full source: function prototype, implementation, and test harness
README.md     — This file
```
