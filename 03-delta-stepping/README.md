# Assignment 3 — Static and adaptive Δ-stepping SSSP

## Problem
Find shortest-path distances from each supplied source in a directed graph with non-negative integer weights. The graph is represented by CSR arrays. Fixed-width buckets and adaptive batches are both supported.

## GPU implementation
- Use atomic minimum updates for tentative distances and atomic queue-state transitions to schedule active vertices.
- Drain light edges from the current distance window, then relax heavy edges from the settled vertices.
- Keep two NEAR buffers and a FAR pool; compact stale FAR entries before sorting by distance using Thrust.
- In adaptive mode choose the K-th sorted distance (or the last available) as the inclusive cutoff; all equal-distance boundary vertices are promoted together.
- Select warp-per-vertex traversal for small frontiers and thread-per-vertex traversal for larger ones.

## Usage
```sh
make build/sssp
./build/sssp 03-delta-stepping/example.txt build/distances.txt
diff -u 03-delta-stepping/expected.txt build/distances.txt
```

The input begins with delta and K (delta ≥ 0 for fixed width; delta = -1 and K > 0 for adaptive), followed by the vertex count, edge count, source count, source indices, CSR offsets, neighbor IDs and weights. The output from this submission includes the source ID, adaptive-width trace if applicable, then vertex distances (INT_MAX for unreachable vertices).

Source: [sssp.cu](sssp.cu).
