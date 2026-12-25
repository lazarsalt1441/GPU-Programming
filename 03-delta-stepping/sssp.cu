#include <algorithm>
#include <climits>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <utility>

#include <cuda_runtime.h>
#include <thrust/binary_search.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>

#define INF INT_MAX
#define BLOCK_SIZE 256

enum QueueState : int {
    STATE_NONE = 0,
    STATE_NEAR = 1,
    STATE_FAR = 2
};

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t error__ = (call);                                            \
        if (error__ != cudaSuccess) {                                            \
            std::cerr << "CUDA error at " << __FILE__ << ':' << __LINE__        \
                      << ": " << cudaGetErrorString(error__) << '\n';            \
            std::exit(EXIT_FAILURE);                                             \
        }                                                                       \
    } while (0)

// Move v to the earliest queue for which its current distance is eligible.
// A FAR entry that becomes NEAR is deliberately left in the FAR array; it is
// a harmless ghost and is pruned before the next bucket decision.
__device__ __forceinline__ void enqueue_after_improvement(
    int v,
    int cutoff,
    const int *tent,
    int *queue_state,
    int *near_out,
    int *near_count,
    int *far,
    int *far_count)
{
    const int best = atomicAdd(const_cast<int *>(&tent[v]), 0);

    if (best <= cutoff) {
        int state = atomicAdd(&queue_state[v], 0);
        while (state != STATE_NEAR) {
            const int previous = atomicCAS(&queue_state[v], state, STATE_NEAR);
            if (previous == state) {
                near_out[atomicAdd(near_count, 1)] = v;
                return;
            }
            state = previous;
        }
    } else {
        if (atomicCAS(&queue_state[v], STATE_NONE, STATE_FAR) == STATE_NONE) {
            far[atomicAdd(far_count, 1)] = v;
        }
    }
}

__global__ void initialize_arrays(
    int n,
    int *tent,
    int *queue_state,
    int *settled_state)
{
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) {
        tent[v] = INF;
        queue_state[v] = STATE_NONE;
        settled_state[v] = 0;
    }
}

// This must be a separate, ordered kernel. Setting the source inside the
// parallel initialization kernel would race with the thread that writes
// tent[source] = INF when the source belongs to a different block.
__global__ void initialize_source(
    int source,
    int *tent,
    int *queue_state,
    int *near)
{
    tent[source] = 0;
    queue_state[source] = STATE_NEAR;
    near[0] = source;
}

__global__ void relax_light_vertex(
    const int *near_in,
    int input_count,
    const int *offsets,
    const int *neighs,
    const int *weights,
    int active_delta,
    int cutoff,
    int *tent,
    int *queue_state,
    int *near_out,
    int *near_count,
    int *far,
    int *far_count,
    int *settled,
    int *settled_count,
    int *settled_state)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= input_count) return;

    const int u = near_in[i];
    atomicExch(&queue_state[u], STATE_NONE);
    const int du = atomicAdd(&tent[u], 0);

    if (atomicCAS(&settled_state[u], 0, 1) == 0) {
        settled[atomicAdd(settled_count, 1)] = u;
    }

    for (int e = offsets[u]; e < offsets[u + 1]; ++e) {
        const int w = weights[e];
        if (w > active_delta) continue;

        const int v = neighs[e];
        const int candidate = du + w;
        const int old = atomicMin(&tent[v], candidate);
        if (candidate < old) {
            enqueue_after_improvement(v, cutoff, tent, queue_state,
                                      near_out, near_count, far, far_count);
        }
    }
}

// One warp handles one active vertex. This avoids serializing a very high
// degree source or a small frontier onto a single GPU thread.
__global__ void relax_light_warp(
    const int *near_in,
    int input_count,
    const int *offsets,
    const int *neighs,
    const int *weights,
    int active_delta,
    int cutoff,
    int *tent,
    int *queue_state,
    int *near_out,
    int *near_count,
    int *far,
    int *far_count,
    int *settled,
    int *settled_count,
    int *settled_state)
{
    const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int warp = global_thread >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= input_count) return;

    const int u = near_in[warp];
    if (lane == 0) {
        atomicExch(&queue_state[u], STATE_NONE);
        if (atomicCAS(&settled_state[u], 0, 1) == 0) {
            settled[atomicAdd(settled_count, 1)] = u;
        }
    }
    __syncwarp();

    const int du = atomicAdd(&tent[u], 0);
    for (int e = offsets[u] + lane; e < offsets[u + 1]; e += 32) {
        const int w = weights[e];
        if (w > active_delta) continue;

        const int v = neighs[e];
        const int candidate = du + w;
        const int old = atomicMin(&tent[v], candidate);
        if (candidate < old) {
            enqueue_after_improvement(v, cutoff, tent, queue_state,
                                      near_out, near_count, far, far_count);
        }
    }
}

__global__ void relax_heavy_vertex(
    const int *settled,
    int settled_count,
    const int *offsets,
    const int *neighs,
    const int *weights,
    int active_delta,
    int cutoff,
    int *tent,
    int *queue_state,
    int *near_out,
    int *near_count,
    int *far,
    int *far_count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= settled_count) return;

    const int u = settled[i];
    const int du = atomicAdd(&tent[u], 0);
    for (int e = offsets[u]; e < offsets[u + 1]; ++e) {
        const int w = weights[e];
        if (w <= active_delta) continue;

        const int v = neighs[e];
        const int candidate = du + w;
        const int old = atomicMin(&tent[v], candidate);
        if (candidate < old) {
            enqueue_after_improvement(v, cutoff, tent, queue_state,
                                      near_out, near_count, far, far_count);
        }
    }
}

__global__ void relax_heavy_warp(
    const int *settled,
    int settled_count,
    const int *offsets,
    const int *neighs,
    const int *weights,
    int active_delta,
    int cutoff,
    int *tent,
    int *queue_state,
    int *near_out,
    int *near_count,
    int *far,
    int *far_count)
{
    const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int warp = global_thread >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= settled_count) return;

    const int u = settled[warp];
    const int du = atomicAdd(&tent[u], 0);
    for (int e = offsets[u] + lane; e < offsets[u + 1]; e += 32) {
        const int w = weights[e];
        if (w <= active_delta) continue;

        const int v = neighs[e];
        const int candidate = du + w;
        const int old = atomicMin(&tent[v], candidate);
        if (candidate < old) {
            enqueue_after_improvement(v, cutoff, tent, queue_state,
                                      near_out, near_count, far, far_count);
        }
    }
}

__global__ void clear_settled_marks(
    const int *settled,
    int count,
    int *settled_state)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) settled_state[settled[i]] = 0;
}

// Refresh tentative keys and remove stale FAR entries before selecting Dmin.
__global__ void compact_far(
    const int *far_in,
    int far_count,
    int last_cutoff,
    const int *tent,
    const int *queue_state,
    int *far_out,
    int *keys_out,
    int *output_count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= far_count) return;

    const int v = far_in[i];
    const int key = tent[v];
    if (queue_state[v] == STATE_FAR && key > last_cutoff) {
        const int pos = atomicAdd(output_count, 1);
        far_out[pos] = v;
        keys_out[pos] = key;
    }
}

__global__ void mark_promoted_near(
    const int *vertices,
    int count,
    int *queue_state)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) queue_state[vertices[i]] = STATE_NEAR;
}

static int blocks_for(int count)
{
    return (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
}

static int warp_blocks_for(int vertex_count)
{
    const long long threads = static_cast<long long>(vertex_count) * 32;
    return static_cast<int>((threads + BLOCK_SIZE - 1) / BLOCK_SIZE);
}

void run_delta_stepping_single_source(
    int n,
    int source,
    int delta_mode,
    int K,
    const int *d_offsets,
    const int *d_neighs,
    const int *d_weights,
    int *d_tent,
    int *d_queue_state,
    int *d_settled_state,
    int *d_near_a,
    int *d_near_b,
    int *d_far_a,
    int *d_far_b,
    int *d_far_keys,
    int *d_settled,
    int *d_near_count,
    int *d_far_count,
    int *d_settled_count,
    int *d_compact_count,
    std::ostream &trace)
{
    const bool adaptive = (delta_mode == -1);

    CUDA_CHECK(cudaMemset(d_near_count, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_far_count, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_settled_count, 0, sizeof(int)));
    initialize_arrays<<<blocks_for(n), BLOCK_SIZE>>>(
        n, d_tent, d_queue_state, d_settled_state);
    CUDA_CHECK(cudaGetLastError());
    initialize_source<<<1, 1>>>(source, d_tent, d_queue_state, d_near_a);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    int *near_in = d_near_a;
    int *near_out = d_near_b;
    int *far = d_far_a;
    int *far_scratch = d_far_b;

    int near_count = 1;
    int far_count = 0;
    int last_cutoff = adaptive ? 0 : std::max(delta_mode, 0);
    int active_delta = adaptive ? 1 : std::max(delta_mode, 0);

    while (near_count > 0 || far_count > 0) {
        // Phase 1: repeatedly drain light-edge work in the active window.
        while (near_count > 0) {
            CUDA_CHECK(cudaMemset(d_near_count, 0, sizeof(int)));

            if (near_count < 4096) {
                relax_light_warp<<<warp_blocks_for(near_count), BLOCK_SIZE>>>(
                    near_in, near_count, d_offsets, d_neighs, d_weights,
                    active_delta, last_cutoff, d_tent, d_queue_state,
                    near_out, d_near_count, far, d_far_count,
                    d_settled, d_settled_count, d_settled_state);
            } else {
                relax_light_vertex<<<blocks_for(near_count), BLOCK_SIZE>>>(
                    near_in, near_count, d_offsets, d_neighs, d_weights,
                    active_delta, last_cutoff, d_tent, d_queue_state,
                    near_out, d_near_count, far, d_far_count,
                    d_settled, d_settled_count, d_settled_state);
            }
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(&near_count, d_near_count, sizeof(int),
                                  cudaMemcpyDeviceToHost));
            std::swap(near_in, near_out);
        }

        // Phase 2: relax heavy edges exactly once from each vertex settled in
        // this bucket, using its final tentative distance after light closure.
        int settled_count = 0;
        CUDA_CHECK(cudaMemcpy(&settled_count, d_settled_count, sizeof(int),
                              cudaMemcpyDeviceToHost));
        if (settled_count > 0) {
            CUDA_CHECK(cudaMemset(d_near_count, 0, sizeof(int)));
            if (settled_count < 4096) {
                relax_heavy_warp<<<warp_blocks_for(settled_count), BLOCK_SIZE>>>(
                    d_settled, settled_count, d_offsets, d_neighs, d_weights,
                    active_delta, last_cutoff, d_tent, d_queue_state,
                    near_in, d_near_count, far, d_far_count);
            } else {
                relax_heavy_vertex<<<blocks_for(settled_count), BLOCK_SIZE>>>(
                    d_settled, settled_count, d_offsets, d_neighs, d_weights,
                    active_delta, last_cutoff, d_tent, d_queue_state,
                    near_in, d_near_count, far, d_far_count);
            }
            CUDA_CHECK(cudaGetLastError());

            clear_settled_marks<<<blocks_for(settled_count), BLOCK_SIZE>>>(
                d_settled, settled_count, d_settled_state);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemset(d_settled_count, 0, sizeof(int)));
        }

        CUDA_CHECK(cudaMemcpy(&near_count, d_near_count, sizeof(int),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&far_count, d_far_count, sizeof(int),
                              cudaMemcpyDeviceToHost));

        // This should be empty by the bounded-horizon property, but process it
        // defensively if a graph/input corner case makes a heavy edge eligible.
        if (near_count > 0) continue;
        if (far_count == 0) break;

        // Phase 3: refresh keys, prune ghosts, and deterministically select the
        // next right-inclusive bucket.
        CUDA_CHECK(cudaMemset(d_compact_count, 0, sizeof(int)));
        compact_far<<<blocks_for(far_count), BLOCK_SIZE>>>(
            far, far_count, last_cutoff, d_tent, d_queue_state,
            far_scratch, d_far_keys, d_compact_count);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(&far_count, d_compact_count, sizeof(int),
                              cudaMemcpyDeviceToHost));

        std::swap(far, far_scratch);
        CUDA_CHECK(cudaMemcpy(d_far_count, &far_count, sizeof(int),
                              cudaMemcpyHostToDevice));
        if (far_count == 0) break;

        thrust::device_ptr<int> key_begin(d_far_keys);
        thrust::device_ptr<int> value_begin(far);
        thrust::sort_by_key(key_begin, key_begin + far_count, value_begin);

        int dmin = 0;
        CUDA_CHECK(cudaMemcpy(&dmin, d_far_keys, sizeof(int),
                              cudaMemcpyDeviceToHost));

        int cutoff = dmin;
        if (adaptive) {
            const int target = std::min(K - 1, far_count - 1);
            CUDA_CHECK(cudaMemcpy(&cutoff, d_far_keys + target, sizeof(int),
                                  cudaMemcpyDeviceToHost));
            const int raw_delta = cutoff - dmin;
            trace << raw_delta << '\n';
            active_delta = (raw_delta == 0) ? 1 : raw_delta;
        } else {
            const long long wide_cutoff =
                static_cast<long long>(dmin) + std::max(delta_mode, 0);
            cutoff = static_cast<int>(std::min<long long>(wide_cutoff, INF - 1LL));
            active_delta = std::max(delta_mode, 0);
        }

        const int candidate_count = static_cast<int>(
            thrust::upper_bound(key_begin, key_begin + far_count, cutoff) - key_begin);

        CUDA_CHECK(cudaMemcpy(near_in, far,
                              static_cast<size_t>(candidate_count) * sizeof(int),
                              cudaMemcpyDeviceToDevice));
        mark_promoted_near<<<blocks_for(candidate_count), BLOCK_SIZE>>>(
            near_in, candidate_count, d_queue_state);
        CUDA_CHECK(cudaGetLastError());

        const int remaining = far_count - candidate_count;
        if (remaining > 0) {
            CUDA_CHECK(cudaMemcpy(far_scratch, far + candidate_count,
                                  static_cast<size_t>(remaining) * sizeof(int),
                                  cudaMemcpyDeviceToDevice));
        }
        std::swap(far, far_scratch);
        far_count = remaining;
        near_count = candidate_count;
        last_cutoff = cutoff;

        CUDA_CHECK(cudaMemcpy(d_far_count, &far_count, sizeof(int),
                              cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaDeviceSynchronize());
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <input_file> <output_file>\n";
        return 1;
    }

    std::ifstream infile(argv[1]);
    if (!infile) {
        std::cerr << "Error: Unable to open input file " << argv[1] << '\n';
        return 1;
    }
    std::ofstream outfile(argv[2]);
    if (!outfile) {
        std::cerr << "Error: Unable to open output file " << argv[2] << '\n';
        return 1;
    }

    int delta_mode = 0, K = -1, n = 0, edge_count = 0, source_count = 0;
    infile >> delta_mode >> K;
    infile >> n >> edge_count >> source_count;
    if (!infile || n <= 0 || edge_count < 0 || source_count < 0 ||
        (delta_mode == -1 && K <= 0)) {
        std::cerr << "Error: Invalid input header\n";
        return 1;
    }

    int *sources = new int[source_count];
    int *offsets = new int[n + 1];
    int *neighs = new int[std::max(edge_count, 1)];
    int *weights = new int[std::max(edge_count, 1)];

    for (int i = 0; i < source_count; ++i) infile >> sources[i];
    for (int i = 0; i <= n; ++i) infile >> offsets[i];
    for (int i = 0; i < edge_count; ++i) infile >> neighs[i];
    for (int i = 0; i < edge_count; ++i) infile >> weights[i];
    if (!infile) {
        std::cerr << "Error: Truncated graph input\n";
        delete[] sources;
        delete[] offsets;
        delete[] neighs;
        delete[] weights;
        return 1;
    }

    int *d_offsets = nullptr, *d_neighs = nullptr, *d_weights = nullptr;
    int *d_tent = nullptr, *d_queue_state = nullptr, *d_settled_state = nullptr;
    int *d_near_a = nullptr, *d_near_b = nullptr;
    int *d_far_a = nullptr, *d_far_b = nullptr, *d_far_keys = nullptr;
    int *d_settled = nullptr;
    int *d_near_count = nullptr, *d_far_count = nullptr;
    int *d_settled_count = nullptr, *d_compact_count = nullptr;

    CUDA_CHECK(cudaMalloc(&d_offsets, static_cast<size_t>(n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_neighs,
                          static_cast<size_t>(std::max(edge_count, 1)) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_weights,
                          static_cast<size_t>(std::max(edge_count, 1)) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tent, static_cast<size_t>(n) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_queue_state, static_cast<size_t>(n) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_settled_state, static_cast<size_t>(n) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_near_a, static_cast<size_t>(n) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_near_b, static_cast<size_t>(n) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_far_a, static_cast<size_t>(n) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_far_b, static_cast<size_t>(n) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_far_keys, static_cast<size_t>(n) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_settled, static_cast<size_t>(n) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_near_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_far_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_settled_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_compact_count, sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_offsets, offsets,
                          static_cast<size_t>(n + 1) * sizeof(int),
                          cudaMemcpyHostToDevice));
    if (edge_count > 0) {
        CUDA_CHECK(cudaMemcpy(d_neighs, neighs,
                              static_cast<size_t>(edge_count) * sizeof(int),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_weights, weights,
                              static_cast<size_t>(edge_count) * sizeof(int),
                              cudaMemcpyHostToDevice));
    }

    delete[] offsets;
    delete[] neighs;
    delete[] weights;

    int *host_tent = new int[n];
    for (int i = 0; i < source_count; ++i) {
        const int source = sources[i];
        if (source < 0 || source >= n) {
            std::cerr << "Error: Source vertex out of range\n";
            return 1;
        }

        outfile << source << '\n';
        run_delta_stepping_single_source(
            n, source, delta_mode, K,
            d_offsets, d_neighs, d_weights,
            d_tent, d_queue_state, d_settled_state,
            d_near_a, d_near_b, d_far_a, d_far_b, d_far_keys, d_settled,
            d_near_count, d_far_count, d_settled_count, d_compact_count,
            outfile);

        CUDA_CHECK(cudaMemcpy(host_tent, d_tent,
                              static_cast<size_t>(n) * sizeof(int),
                              cudaMemcpyDeviceToHost));
        for (int v = 0; v < n; ++v) outfile << host_tent[v] << '\n';
    }

    delete[] host_tent;
    delete[] sources;

    CUDA_CHECK(cudaFree(d_offsets));
    CUDA_CHECK(cudaFree(d_neighs));
    CUDA_CHECK(cudaFree(d_weights));
    CUDA_CHECK(cudaFree(d_tent));
    CUDA_CHECK(cudaFree(d_queue_state));
    CUDA_CHECK(cudaFree(d_settled_state));
    CUDA_CHECK(cudaFree(d_near_a));
    CUDA_CHECK(cudaFree(d_near_b));
    CUDA_CHECK(cudaFree(d_far_a));
    CUDA_CHECK(cudaFree(d_far_b));
    CUDA_CHECK(cudaFree(d_far_keys));
    CUDA_CHECK(cudaFree(d_settled));
    CUDA_CHECK(cudaFree(d_near_count));
    CUDA_CHECK(cudaFree(d_far_count));
    CUDA_CHECK(cudaFree(d_settled_count));
    CUDA_CHECK(cudaFree(d_compact_count));

    return 0;
}
