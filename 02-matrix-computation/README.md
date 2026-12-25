# Assignment 2 — Matrix computation

## Problem
For A of shape q×p, B of shape q×r, C of shape p×q, and D of shape r×q, calculate the p×r integer matrix E = AᵀB + CDᵀ. The assignment's dimensions range from 2 to 1024.

## GPU implementation
- Transpose A and D using a shared-memory tile padded by one column to reduce bank conflicts.
- Compute the two matrix products using 16×16 tiles. Each thread accumulates one output element; shared-memory tiles reuse input values across threads.
- Zero-pad out-of-bounds tile loads and synchronize at tile boundaries.
- Add the two intermediate products with an elementwise kernel and transfer E back to the host.

## Usage
```sh
make build/matrix
./build/matrix 02-matrix-computation/example.txt build/matrix-result.txt
```

Input: p q r followed by the four matrices in row-major order. The executable prints elapsed time to stdout and writes the result matrix to the specified output file. A small independent example and expected result are included.

Source: [matrix.cu](matrix.cu).
