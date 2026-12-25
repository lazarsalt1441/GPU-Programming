# GPU Programming in CUDA

Four CUDA/C++ projects from CS6023 (GPU Programming), IIT Madras, covering dense numerical kernels, irregular graph computation, and large-scale discrete simulation.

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
./build/pipeline 01-image-preprocessing/example.txt
./build/matrix 02-matrix-computation/example.txt build/matrix-result.txt
./build/sssp 03-delta-stepping/example.txt build/distances.txt
diff -u 03-delta-stepping/expected.txt build/distances.txt
./build/wildfire
```

The wildfire executable uses a small independently authored header and smoke-test driver, not the original course harness. The original submitted wildfire source exposes run_simulation rather than a main function. For course-format inputs use your authorized course harness and header.

## Implementation details

### 1. Image preprocessing

**Problem:** Transform an RGB image into a fixed-size, normalized single-channel tensor suitable for a vision-model input.

**Implementation:** Four GPU stages perform RGB-to-luminance conversion, align-corners bilinear resize, center crop, and normalization. The intermediate arrays stay on the device between kernel launches; the final result is copied back to the host. See the [project notes](01-image-preprocessing/README.md) for formats and a minimal example.

### 2. Matrix computation

**Problem:** Compute E = AᵀB + CDᵀ for integer matrices A (q×p), B (q×r), C (p×q), D (r×q), with dimensions up to 1024.

**Implementation:** Uses 16×16 shared-memory tiles, boundary-aware loads, a padded transpose tile to reduce shared-memory bank conflicts, and an elementwise addition kernel. See the [project notes](02-matrix-computation/README.md).

### 3. Delta-stepping shortest paths

**Problem:** Compute shortest-path distances from each supplied source of a directed graph with non-negative integer edge weights, supporting static and adaptive Δ-stepping. The assignment supports up to two million vertices.

**Implementation:** Uses CSR and NEAR/FAR frontiers, atomic distance updates, light-edge closure and heavy-edge processing, frontier compaction, Thrust sorting, and a right-inclusive adaptive cutoff that retains ties together. See the [project notes](03-delta-stepping/README.md).

### 4. Wildfire simulation

**Problem:** Simulate wildfire spread on a terrain grid of up to 8192×8192 cells, with wind, elevation-dependent ignition, finite fuel, and firefighting crews that move, extinguish fires and refill water at stations.

**Implementation:** Switches sparse/dense traversal on the device, uses an active burning-cell worklist, spatial pruning for crew targeting, shared-memory tile updates for dense fires, CUDA graph replay and sparse final-state compaction. See the [project notes](04-wildfire/README.md).

## Source provenance

The four assignment source files are the original user-supplied submissions, retained byte-for-byte under descriptive filenames. The build file, project notes, wildfire header/driver and small examples are separate portfolio support files. The problem statements were used to summarize the tasks in original wording. No course test suite or original harness is distributed. The CUDA programs have not been recompiled or GPU-retested as part of this repository setup.
