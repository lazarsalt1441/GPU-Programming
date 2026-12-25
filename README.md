# GPU Programming in CUDA

Four CUDA/C++ implementations from CS6023 (GPU Programming), IIT Madras.

| Assignment | Implementation | GPU techniques |
| --- | --- | --- |
| 1 | [Image preprocessing pipeline](01-image-preprocessing/pipeline.cu) | Per-pixel kernels, bilinear interpolation, 2-D thread blocks, device-resident intermediates |
| 2 | [Matrix computation](02-matrix-computation/matrix.cu) | Shared-memory tiled multiplication, padded shared-memory transpose, coalesced global accesses, 2-D grid |
| 3 | [Delta-stepping shortest paths](03-delta-stepping/sssp.cu) | CSR graphs, atomic relaxation, warp- and thread-per-vertex kernels, frontier compaction, Thrust sorting |
| 4 | [Wildfire simulation](04-wildfire/wildfire.cu) | Sparse worklists, shared-memory stencil tiling, spatial pruning, CUDA graphs, warp-aggregated atomics, compact transfers |

## Build

Requires an NVIDIA GPU, a compatible driver, CUDA Toolkit (with Thrust), and Make. The default target architecture is sm_70 (Volta); override ARCH for your hardware. Assignment 4 uses CUDA graphs and stream-ordered allocation APIs, so use a toolkit that supports them (e.g. CUDA 12.x).

```sh
make ARCH=sm_70
```

## Run

Each of the first three programs implements the corresponding assignment's text input/output format.

```sh
./build/pipeline input.txt
./build/matrix input.txt output.txt
./build/sssp 03-delta-stepping/example.txt build/distances.txt
diff -u 03-delta-stepping/expected.txt build/distances.txt
./build/wildfire
```

The wildfire executable uses a small independently authored header and smoke-test driver, not the original course harness. The original submitted wildfire source exposes run_simulation rather than a main function. For course-format inputs use your authorized course harness and header.

## Implementation details

### 1. Image preprocessing

Four GPU stages perform RGB-to-luminance conversion, align-corners bilinear resize, center crop, and normalization. The intermediate arrays stay on the device between kernel launches; the final result is copied back to the host. Input: original/resize/crop heights and widths, normalization mean and standard deviation, and RGB values.

### 2. Matrix computation

Computes E = A^T B + C D^T for integer matrices A (q×p), B (q×r), C (p×q), D (r×q). Uses 16×16 shared-memory tiles, boundary-aware loads, a padded transpose tile to help avoid shared-memory bank conflicts, and an elementwise addition kernel. Input starts with p, q, r followed by A, B, C and D in row-major order.

### 3. Delta-stepping shortest paths

Uses a compressed sparse row (CSR) graph and NEAR/FAR frontiers. Repeated light-edge relaxation closes a bucket before heavy-edge processing, with atomic distance updates and queue-state transitions. Warp-per-vertex and thread-per-vertex kernels target different frontier sizes. Far-frontier compaction and sorting select the next bucket. A small fixed-width example and expected output are included.

### 4. Wildfire simulation

Updates an evolving grid of fuel and fire state with wind, terrain and firefighting crews. The optimized implementation switches sparse/dense traversal on the device, uses an active burning-cell worklist, spatial pruning for crew targeting, shared-memory tile updates for dense fires, CUDA graph replay and sparse final-state compaction.

## Source provenance

The four assignment source files are the original user-supplied submissions, retained byte-for-byte under descriptive filenames. The build file, wildfire header/driver and small graph sample are separate portfolio support files. No course test suite or original harness is distributed. The CUDA programs have not been recompiled or GPU-retested as part of this repository setup.
