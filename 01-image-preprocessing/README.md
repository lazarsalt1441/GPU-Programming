# Assignment 1 — Image preprocessing

## Problem
Produce a normalized grayscale image tensor from interleaved RGB bytes. The target tensor's dimensions may differ from the input.

## GPU implementation
- Convert each RGB pixel to floating-point luminance using BT.601 coefficients.
- Resize using bilinear interpolation, mapping the corners of the two images to each other.
- Extract the center crop using an integer offset.
- Normalize each value as (pixel / 255 - mean) / standard deviation.

Each stage has its own CUDA kernel, launched on a two-dimensional grid with 16×16 threads per block. Intermediate buffers stay on the GPU. Bounds checks handle incomplete thread blocks.

## Usage
From the repository root:

```sh
make build/pipeline
./build/pipeline 01-image-preprocessing/example.txt
```

Input: H W, resized H W, crop H W, mean and standard deviation, followed by interleaved RGB integers in row-major order. Output: crop dimensions and floating-point tensor values. The included independent example keeps a 2×2 black-and-white input unchanged in size and normalizes it to 0 or 1; an expected output file is provided.

Source: [pipeline.cu](pipeline.cu).
