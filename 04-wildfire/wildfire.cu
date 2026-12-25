// Design
//   * The state grid is updated in place. Inside a step, a cell that ignites
//     is first marked IGNITING (not BURNING), so every heat computation still
//     sees the grid as it was at the start of the step.
//   * Stations and unburnt cells with no fuel get their own internal states,
//     so "can this cell ignite?" is a single byte read (state == UNBURNT).
//     Both are turned back into UNBURNT at the end.
//   * Each step runs either in worklist mode (few burning cells) or in
//     full-grid mode (many); the switch is a fraction of N * N (FULL_DIV).
//     Both modes produce the list of cells burning after the step, which the
//     crews and the next step use.
//   * Worklist ignition needs no atomics on the grid: an unburnt cell is
//     "owned" by the first burning cell (raster order) of its 5x5 square, and
//     only its owner may ignite it. Each burning cell loads the 9x9 burning
//     bitmask around it once and does the owner tests with bit operations.
//     A burning cell with no unburnt cell around it can never ignite anything
//     again; it is flagged in the list and skipped from then on.
//   * All counters live on the GPU and the mode is chosen on the GPU, so the
//     step loop never waits for the host. Steps are recorded once into a
//     CUDA graph and replayed.
//   * One block per crew finds its closest burning cell. Small fires: the
//     block scans the worklist with a parallel reduction. Large fires: a
//     two-level tile index (which tiles hold a burning cell this step) bounds
//     the answer, and only the tiles that can contain it are scanned. Both
//     respect the tie-break through a packed key (steps, row, column).
//   * Only cells that ever burned differ from the host arrays (state starts
//     all unburnt, fuel holds the input). When few did, they are compacted on
//     the GPU in index order and copied back instead of the whole grids.

#include "wildfire.h"

#define BLOCK_SIZE 256 

// ---- tuning knobs (all can be overridden with -D for benchmarking) ----

#ifndef FULL_DIV
#define FULL_DIV 48
#endif

#ifndef SPATIAL_MIN
#define SPATIAL_MIN 16384
#endif

#ifndef BLOCKS_PER_SM
#define BLOCKS_PER_SM 16
#endif

#ifndef LIST_BPS
#define LIST_BPS 2
#endif

#ifndef PIN_PTS_MIN
#define PIN_PTS_MIN (16 << 20)
#endif

#ifndef PIN_OUT
#define PIN_OUT 0
#endif
#ifndef CREW_THREADS
#define CREW_THREADS 256
#endif

#ifndef SUB_T
#define SUB_T 8
#endif
#ifndef BIG_T
#define BIG_T 64
#endif
#ifndef MAX_CAND
#define MAX_CAND 1024
#endif
// Steps recorded per CUDA graph (0 = plain kernel launches).
#ifndef GRAPH_STEPS
#define GRAPH_STEPS 16
#endif
// Page-lock the harness buffers for faster copies.
#ifndef PIN_HOST
#define PIN_HOST 1
#endif
// Use the stream-ordered memory pool (non-blocking frees) from this many
// cells up; smaller grids use plain cudaMalloc / cudaFree.
#ifndef POOL_MIN
#define POOL_MIN 2000000000 // measured: the pool set-up costs ~9 ms, more than it saves
#endif
// Copy back only the changed cells when changed * COMPACT_DIV <= N * N.
#ifndef COMPACT_DIV
#define COMPACT_DIV 8
#endif


#define IGNITING 4 // ignited in this step, burning from the next step
#define INERT    5 // unburnt with no fuel: can never ignite
#define STATION  6 // fire station: never ignites
#define NO_KEY 0xFFFFFFFFFFFFFFFFULL
// worklist entries: cell index, plus a flag for "no unburnt cell around"
#define EXH      (1 << 30)
#define IDX_MASK (EXH - 1)
// final compaction: cells per block
#define CHUNK 4096

struct Ctl {
    int n;      // burning cells at the start of the step (= current list)
    int m;      // worklist mode: cells ignited so far (nxt[0..m))
    int surv;   // cells appended after them (nxt[m..m+surv))
    int step;   // steps done so far
    int dirty;  // at the end: cells that ever burned
};



__device__ __forceinline__ unsigned long long pack_key(int s, int r, int c)
{
    return ((unsigned long long)s << 26) | ((unsigned long long)r << 13) | (unsigned long long)c;
}

__device__ __forceinline__ int steps_to(int d, int R) { return (d + R - 1) / R; }

__device__ __forceinline__ bool full_mode(int n, int cells)
{
    return (long long)n * FULL_DIV >= (long long)cells;
}

// Heat from one burning source to a target at offset (orr, oc) from it,
// Algorithm 1 lines 6-17.
__device__ __forceinline__ int heat_from(const Params &p, int orr, int oc, int et, int es)
{
    int a = p.H, b = 1;
    if ((orr == p.dr && oc == p.dc) || (orr == 2 * p.dr && oc == 2 * p.dc))
        a *= p.W;
    else if ((orr == -p.dr && oc == -p.dc) || (orr == -2 * p.dr && oc == -2 * p.dc))
        b *= p.W;
    int delta = et - es;
    if (delta > p.D) a *= p.S;
    else if (delta < -p.D) b *= p.S;
    return a / b;
}

// Append with one atomic per warp. Every lane of the warp must call it.
__device__ __forceinline__ void warp_append(bool want, int value, int *list, int base, int *cnt)
{
    unsigned mask = __ballot_sync(0xffffffffu, want);
    if (mask == 0) return;
    int lane = threadIdx.x & 31;
    int leader = __ffs(mask) - 1;
    int pos = 0;
    if (lane == leader) pos = atomicAdd(cnt, __popc(mask));
    pos = __shfl_sync(0xffffffffu, pos, leader);
    if (want) list[base + pos + __popc(mask & ((1u << lane) - 1))] = value;
}

__global__ void init_grid_kernel(uint8_t *state, const uint8_t *fuel, int cells)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cells; i += gridDim.x * blockDim.x)
        state[i] = fuel[i] ? UNBURNT : INERT;
}

__global__ void init_points_kernel(uint8_t *state, int N, const int *fires, int F,
                                   const int *stations, int K, int *list)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < F) {
        int idx = fires[2 * i] * N + fires[2 * i + 1];
        state[idx] = BURNING;
        list[i] = idx;
    }
    if (i < K) state[stations[2 * i] * N + stations[2 * i + 1]] = STATION;
}

// Marks which tiles hold a burning cell this step (stamp = step + 1).
__global__ void stamp_kernel(const Ctl *ctl, int *const *lists, int N, int nsub, int nbig,
                             int *sstamp, int *bstamp)
{
    int n = ctl->n;
    if (n < SPATIAL_MIN) return;
    int sv = ctl->step + 1;
    const int *cur = lists[ctl->step & 1];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        int idx = cur[i] & IDX_MASK;
        int r = idx / N, c = idx - r * N;
        sstamp[(r / SUB_T) * nsub + c / SUB_T] = sv;
        bstamp[(r / BIG_T) * nbig + c / BIG_T] = sv;
    }
}

__device__ __forceinline__ unsigned long long block_min(unsigned long long v, unsigned long long *sh)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        unsigned long long w = __shfl_down_sync(0xffffffffu, v, o);
        if (w < v) v = w;
    }
    __syncthreads(); // sh may still be read by a previous call
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    v = NO_KEY;
    for (int k = 0; k < (int)(blockDim.x >> 5); k++)
        if (sh[k] < v) v = sh[k];
    return v;
}

// Steps from (cr, cc) to the nearest / farthest point of a rectangle.
__device__ __forceinline__ int rect_lb(int cr, int cc, int r0, int r1, int c0, int c1, int R)
{
    int dr = r0 - cr > 0 ? r0 - cr : (cr - r1 > 0 ? cr - r1 : 0);
    int dc = c0 - cc > 0 ? c0 - cc : (cc - c1 > 0 ? cc - c1 : 0);
    return steps_to(dr > dc ? dr : dc, R);
}
__device__ __forceinline__ int rect_ub(int cr, int cc, int r0, int r1, int c0, int c1, int R)
{
    int dr = max(abs(cr - r0), abs(cr - r1));
    int dc = max(abs(cc - c0), abs(cc - c1));
    return steps_to(dr > dc ? dr : dc, R);
}

// One block per crew: choose the target, walk, put out a fire / refill.
__global__ void __launch_bounds__(CREW_THREADS)
crew_kernel(int *crews, const Ctl *ctl, int *const *lists, const uint8_t *state, uint8_t *wet,
            const int *stations, int K, Params p, int nsub, int nbig,
            const int *sstamp, const int *bstamp)
{
    __shared__ unsigned long long sh[CREW_THREADS / 32];
    __shared__ int cand[MAX_CAND];
    __shared__ int ncand;
    const int crew = blockIdx.x;
    const int N = p.N, R = p.R, tid = threadIdx.x, nt = blockDim.x;
    const int cr = crews[3 * crew], cc = crews[3 * crew + 1], w = crews[3 * crew + 2];
    const int n = ctl->n;
    const int *cur = lists[ctl->step & 1];
    unsigned long long key = NO_KEY;

    if (w <= 0) {
        for (int k = tid; k < K; k += nt) {
            int r = stations[2 * k], c = stations[2 * k + 1];
            int d = max(abs(r - cr), abs(c - cc));
            unsigned long long kk = pack_key(steps_to(d, R), r, c);
            if (kk < key) key = kk;
        }
        key = block_min(key, sh);
    } else if (n > 0) {
        bool brute = n < SPATIAL_MIN;
        if (!brute) {
            const int sv = ctl->step + 1;
            // Pass A: an upper bound U from the big tiles that hold a fire.
            unsigned long long u = NO_KEY;
            for (int t = tid; t < nbig * nbig; t += nt) {
                if (bstamp[t] != sv) continue;
                int r0 = (t / nbig) * BIG_T, c0 = (t % nbig) * BIG_T;
                int ub = rect_ub(cr, cc, r0, min(r0 + BIG_T, N) - 1, c0, min(c0 + BIG_T, N) - 1, R);
                if ((unsigned long long)ub < u) u = ub;
            }
            const int U = (int)block_min(u, sh);
            // Pass B: big tiles that may hold a cell within U steps.
            if (tid == 0) ncand = 0;
            __syncthreads();
            for (int t = tid; t < nbig * nbig; t += nt) {
                if (bstamp[t] != sv) continue;
                int r0 = (t / nbig) * BIG_T, c0 = (t % nbig) * BIG_T;
                if (rect_lb(cr, cc, r0, min(r0 + BIG_T, N) - 1, c0, min(c0 + BIG_T, N) - 1, R) > U)
                    continue;
                int pos = atomicAdd(&ncand, 1);
                if (pos < MAX_CAND) cand[pos] = t;
            }
            __syncthreads();
            const int nc = ncand;
            if (nc > MAX_CAND) {
                brute = true; // too many candidates: fall back to the list scan
            } else {
                const int per = (BIG_T / SUB_T) * (BIG_T / SUB_T);
                const int side = BIG_T / SUB_T;
                // Pass C: a tighter bound U2 from the sub-tiles of the candidates.
                u = NO_KEY;
                for (int q = tid; q < nc * per; q += nt) {
                    int t = cand[q / per], j = q % per;
                    int sr = (t / nbig) * side + j / side, sc = (t % nbig) * side + j % side;
                    int r0 = sr * SUB_T, c0 = sc * SUB_T;
                    if (r0 >= N || c0 >= N || sstamp[sr * nsub + sc] != sv) continue;
                    int ub = rect_ub(cr, cc, r0, min(r0 + SUB_T, N) - 1, c0, min(c0 + SUB_T, N) - 1, R);
                    if ((unsigned long long)ub < u) u = ub;
                }
                const int U2 = (int)block_min(u, sh);
                // Pass D: scan the cells of the sub-tiles that can hold the answer.
                for (int q = tid; q < nc * per; q += nt) {
                    int t = cand[q / per], j = q % per;
                    int sr = (t / nbig) * side + j / side, sc = (t % nbig) * side + j % side;
                    int r0 = sr * SUB_T, c0 = sc * SUB_T;
                    if (r0 >= N || c0 >= N || sstamp[sr * nsub + sc] != sv) continue;
                    int r1 = min(r0 + SUB_T, N) - 1, c1 = min(c0 + SUB_T, N) - 1;
                    if (rect_lb(cr, cc, r0, r1, c0, c1, R) > U2) continue;
                    for (int r = r0; r <= r1; r++)
                        for (int c = c0; c <= c1; c++) {
                            if (state[r * N + c] != BURNING) continue;
                            int d = max(abs(r - cr), abs(c - cc));
                            unsigned long long kk = pack_key(steps_to(d, R), r, c);
                            if (kk < key) key = kk;
                        }
                }
                key = block_min(key, sh);
            }
        }
        if (brute) {
            key = NO_KEY;
            for (int i = tid; i < n; i += nt) {
                int idx = cur[i] & IDX_MASK;
                int r = idx / N, c = idx - r * N;
                int d = max(abs(r - cr), abs(c - cc));
                unsigned long long kk = pack_key(steps_to(d, R), r, c);
                if (kk < key) key = kk;
            }
            key = block_min(key, sh);
        }
    }

    if (tid != 0) return;
    int nr = cr, nc2 = cc, nw = w;
    if (key != NO_KEY) {
        int tr = (int)((key >> 13) & 8191ULL), tc = (int)(key & 8191ULL);
        int dr = tr - nr, dc = tc - nc2;
        int mr = min(abs(dr), R), mc = min(abs(dc), R);
        nr += dr < 0 ? -mr : mr;
        nc2 += dc < 0 ? -mc : mc;
    }
    int idx = nr * N + nc2;
    uint8_t s = state[idx]; // the grid at the start of the step
    if (nw > 0 && s == BURNING) {
        wet[idx] = 1;
        nw--;
    }
    if (s == STATION) nw = p.X;
    crews[3 * crew] = nr; crews[3 * crew + 1] = nc2; crews[3 * crew + 2] = nw;
}

// Worklist ignition: each burning cell ignites the unburnt cells it owns.
__global__ void ignite_list_kernel(uint8_t *state, const uint8_t *elev, Params p, Ctl *ctl,
                                   int *const *lists)
{
    const int n = ctl->n;
    const int N = p.N;
    if (full_mode(n, N * N)) return;
    int *cur = lists[ctl->step & 1];
    int *nxt = lists[(ctl->step & 1) ^ 1];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int e = cur[i];
        if (e & EXH) continue; // nothing left to ignite around it
        const int s = e;
        const int sr = s / N, sc = s - sr * N;
        // candidates: unburnt cells in the 5x5 square (bit (a+2)*5 + (b+2))
        unsigned candm = 0;
        #pragma unroll
        for (int a = -2; a <= 2; a++) {
            int r = sr + a;
            if (r < 0 || r >= N) continue;
            #pragma unroll
            for (int b = -2; b <= 2; b++) {
                int c = sc + b;
                if (c < 0 || c >= N) continue;
                if (state[r * N + c] == UNBURNT) candm |= 1u << ((a + 2) * 5 + (b + 2));
            }
        }
        if (!candm) {
            // Cells never become unburnt again, so this stays true.
            cur[i] = e | EXH;
            continue;
        }
        // burning bitmask of the 9x9 square, row k = sr + k - 4, bit l = col sc + l - 4
        unsigned rows[9];
        #pragma unroll
        for (int k = 0; k < 9; k++) {
            unsigned m = 0;
            int r = sr + k - 4;
            if (r >= 0 && r < N) {
                #pragma unroll
                for (int l = 0; l < 9; l++) {
                    int c = sc + l - 4;
                    if (c >= 0 && c < N && state[r * N + c] == BURNING) m |= 1u << l;
                }
            }
            rows[k] = m;
        }
        while (candm) {
            int bit = __ffs(candm) - 1;
            candm &= candm - 1;
            int a = bit / 5 - 2, b = bit % 5 - 2; // target offset from s
            // target window in local coords: rows a+2..a+6, cols b+2..b+6
            unsigned cm = 0x1Fu << (b + 2);
            bool owner = (rows[4] & cm & 0xFu) == 0; // same row, left of s
            for (int k = a + 2; k < 4; k++)
                if (rows[k] & cm) owner = false;
            if (!owner) continue;
            const int tr = sr + a, tc = sc + b, t = tr * N + tc;
            const int et = elev[t];
            int heat = 0;
            for (int k = a + 2; k <= a + 6 && heat < p.I; k++) {
                unsigned m = rows[k] & cm;
                while (m) {
                    int l = __ffs(m) - 1;
                    m &= m - 1;
                    int rs = sr + k - 4, cs = sc + l - 4;
                    heat += heat_from(p, tr - rs, tc - cs, et, elev[rs * N + cs]);
                    if (heat >= p.I) break;
                }
            }
            if (heat >= p.I) {
                state[t] = IGNITING;
                nxt[atomicAdd(&ctl->m, 1)] = t;
            }
        }
    }
}

// Worklist mode: burn the cells of the current list; the m ignited cells
// (already in nxt[0..m)) become burning; surviving cells are appended.
__global__ void update_list_kernel(uint8_t *state, uint8_t *fuel, uint8_t *wet, Ctl *ctl,
                                   int *const *lists, int cells)
{
    const int n = ctl->n, m = ctl->m;
    if (full_mode(n, cells)) return;
    const int *cur = lists[ctl->step & 1];
    int *nxt = lists[(ctl->step & 1) ^ 1];
    const int stride = gridDim.x * blockDim.x;
    for (int base = blockIdx.x * blockDim.x; base < n + m; base += stride) {
        const int i = base + threadIdx.x;
        bool keep = false;
        int e = 0;
        if (i < n) {
            e = cur[i];
            const int cell = e & IDX_MASK;
            int f = (int)fuel[cell] - 1;
            fuel[cell] = (uint8_t)f;
            if (wet[cell]) {
                state[cell] = WET;
                wet[cell] = 0;
            } else if (f <= 0) {
                state[cell] = BURNT;
            } else {
                keep = true;
            }
        } else if (i < n + m) {
            state[nxt[i - n]] = BURNING;
        }
        warp_append(keep, e, nxt, m, &ctl->surv);
    }
}

// Full-grid mode, phase 1: unburnt cells may ignite. Each block handles
// 32x32 tiles: the tile and its 2-cell halo are loaded into shared memory
// once, and tiles with nothing burning nearby are skipped. Concurrent writes
// only turn UNBURNT into IGNITING, which no heat computation counts, so the
// snapshot in shared memory stays exact for "is it burning".
#define TS 32
__global__ void __launch_bounds__(BLOCK_SIZE)
ignite_full_kernel(uint8_t *state, const uint8_t *elev, Params p, const Ctl *ctl)
{
    __shared__ uint8_t tile[TS + 4][TS + 4];
    const int N = p.N;
    if (!full_mode(ctl->n, N * N)) return;
    const int nt = (N + TS - 1) / TS;
    const int tid = threadIdx.x;
    for (int t = blockIdx.x; t < nt * nt; t += gridDim.x) {
        const int r0 = (t / nt) * TS, c0 = (t % nt) * TS;
        int any = 0;
        for (int j = tid; j < (TS + 4) * (TS + 4); j += BLOCK_SIZE) {
            int lr = j / (TS + 4), lc = j - lr * (TS + 4);
            int gr = r0 + lr - 2, gc = c0 + lc - 2;
            uint8_t v = INERT;
            if (gr >= 0 && gr < N && gc >= 0 && gc < N) v = state[gr * N + gc];
            tile[lr][lc] = v;
            any |= v == BURNING;
        }
        any = __syncthreads_or(any);
        if (any) {
            const int lc = tid % TS;
            for (int lr = tid / TS; lr < TS; lr += BLOCK_SIZE / TS) {
                const int r = r0 + lr, c = c0 + lc;
                if (r >= N || c >= N || tile[lr + 2][lc + 2] != UNBURNT) continue;
                int et = -1, heat = 0;
                for (int a = 0; a < 5 && heat < p.I; a++)
                    for (int b = 0; b < 5; b++) {
                        if (tile[lr + a][lc + b] != BURNING) continue;
                        if (et < 0) et = elev[r * N + c];
                        int rs = r + a - 2, cs = c + b - 2;
                        heat += heat_from(p, 2 - a, 2 - b, et, elev[rs * N + cs]);
                        if (heat >= p.I) break;
                    }
                if (heat >= p.I) state[r * N + c] = IGNITING;
            }
        }
        __syncthreads(); // before the next tile overwrites the shared copy
    }
}

// Full-grid mode, phase 2: burn, ignite, and list the cells burning next step.
__global__ void update_full_kernel(uint8_t *state, uint8_t *fuel, uint8_t *wet, Ctl *ctl,
                                   int *const *lists, int cells)
{
    if (!full_mode(ctl->n, cells)) return;
    int *nxt = lists[(ctl->step & 1) ^ 1];
    const int stride = gridDim.x * blockDim.x;
    for (int base = blockIdx.x * blockDim.x; base < cells; base += stride) {
        const int i = base + threadIdx.x;
        bool keep = false;
        if (i < cells) {
            const uint8_t s = state[i];
            if (s == BURNING) {
                int f = (int)fuel[i] - 1;
                fuel[i] = (uint8_t)f;
                if (wet[i]) {
                    state[i] = WET;
                    wet[i] = 0;
                } else if (f <= 0) {
                    state[i] = BURNT;
                } else {
                    keep = true;
                }
            } else if (s == IGNITING) {
                state[i] = BURNING;
                keep = true;
            }
        }
        warp_append(keep, i, nxt, 0, &ctl->surv);
    }
}

__global__ void advance_kernel(Ctl *ctl)
{
    ctl->n = ctl->m + ctl->surv;
    ctl->m = 0;
    ctl->surv = 0;
    ctl->step++;
}

// End: internal states back to UNBURNT, count cells that ever burned per chunk.
__global__ void finish_kernel(uint8_t *state, int cells, int *chunkCnt, Ctl *ctl)
{
    __shared__ int tot;
    if (threadIdx.x == 0) tot = 0;
    __syncthreads();
    const int base = blockIdx.x * CHUNK;
    int cnt = 0;
    for (int j = threadIdx.x; j < CHUNK; j += blockDim.x) {
        int i = base + j;
        if (i >= cells) break;
        uint8_t s = state[i];
        if (s >= INERT) state[i] = UNBURNT;
        else if (s != UNBURNT) cnt++;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) cnt += __shfl_down_sync(0xffffffffu, cnt, o);
    if ((threadIdx.x & 31) == 0 && cnt) atomicAdd(&tot, cnt);
    __syncthreads();
    if (threadIdx.x == 0) {
        chunkCnt[blockIdx.x] = tot;
        if (tot) atomicAdd(&ctl->dirty, tot);
    }
}

// Exclusive scan of the chunk counts (one block).
__global__ void scan_kernel(int *cnt, int nchunks)
{
    __shared__ int part[1024];
    const int per = (nchunks + blockDim.x - 1) / blockDim.x;
    const int b0 = threadIdx.x * per;
    int sum = 0;
    for (int k = 0; k < per && b0 + k < nchunks; k++) sum += cnt[b0 + k];
    part[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0;
        for (int k = 0; k < (int)blockDim.x; k++) { int v = part[k]; part[k] = run; run += v; }
    }
    __syncthreads();
    int run = part[threadIdx.x];
    for (int k = 0; k < per && b0 + k < nchunks; k++) {
        int v = cnt[b0 + k];
        cnt[b0 + k] = run;
        run += v;
    }
}

// Writes (index, state, fuel) of every changed cell, in index order.
__global__ void compact_kernel(const uint8_t *state, const uint8_t *fuel, int cells,
                               const int *chunkOff, int *oIdx, uint8_t *oSt, uint8_t *oFu)
{
    __shared__ int wsum[BLOCK_SIZE / 32];
    const int base = blockIdx.x * CHUNK;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int run = chunkOff[blockIdx.x];
    for (int j = 0; j < CHUNK; j += BLOCK_SIZE) {
        const int i = base + j + threadIdx.x;
        uint8_t s = 0;
        if (i < cells && base + j < cells) s = state[i];
        bool want = s != UNBURNT;
        unsigned mask = __ballot_sync(0xffffffffu, want);
        if (lane == 0) wsum[warp] = __popc(mask);
        __syncthreads();
        int before = 0, total = 0;
        for (int w = 0; w < BLOCK_SIZE / 32; w++) {
            if (w < warp) before += wsum[w];
            total += wsum[w];
        }
        if (want) {
            int pos = run + before + __popc(mask & ((1u << lane) - 1));
            oIdx[pos] = i;
            oSt[pos] = s;
            oFu[pos] = fuel[i];
        }
        run += total;
        __syncthreads();
    }
}

// ============================================================================
// SIMULATION DRIVER
// ============================================================================

struct Sim {
    Params p;
    int C, K, cells, nsub, nbig, gridBlocks, listBlocks;
    uint8_t *state, *fuel, *elev, *wet;
    int **lists, *crews, *stations, *sstamp, *bstamp;
    Ctl *ctl;
};

static void launch_step(const Sim &s, cudaStream_t st)
{
    if (s.C > 0) {
        if (s.sstamp)
            stamp_kernel<<<s.listBlocks, BLOCK_SIZE, 0, st>>>(s.ctl, s.lists, s.p.N, s.nsub, s.nbig,
                                                              s.sstamp, s.bstamp);
        crew_kernel<<<s.C, CREW_THREADS, 0, st>>>(s.crews, s.ctl, s.lists, s.state, s.wet, s.stations,
                                                 s.K, s.p, s.nsub, s.nbig, s.sstamp, s.bstamp);
    }
    ignite_list_kernel<<<s.listBlocks, BLOCK_SIZE, 0, st>>>(s.state, s.elev, s.p, s.ctl, s.lists);
    update_list_kernel<<<s.listBlocks, BLOCK_SIZE, 0, st>>>(s.state, s.fuel, s.wet, s.ctl, s.lists,
                                                             s.cells);
    ignite_full_kernel<<<s.gridBlocks, BLOCK_SIZE, 0, st>>>(s.state, s.elev, s.p, s.ctl);
    update_full_kernel<<<s.gridBlocks, BLOCK_SIZE, 0, st>>>(s.state, s.fuel, s.wet, s.ctl, s.lists,
                                                             s.cells);
    advance_kernel<<<1, 1, 0, st>>>(s.ctl);
}

static int blocks_for(long long n)
{
    return (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
}

static bool g_pool = false;
template <class T> static void dalloc(T **p, size_t bytes, cudaStream_t st)
{
    if (g_pool) cudaMallocAsync((void **)p, bytes ? bytes : 1, st);
    else cudaMalloc((void **)p, bytes ? bytes : 1);
}
static void dfree(void *p, cudaStream_t st)
{
    if (g_pool) cudaFreeAsync(p, st);
    else cudaFree(p);
}

void run_simulation(Params p, uint8_t *state, uint8_t *fuel, const uint8_t *elev,
                    int F, const int *fires, int K, const int *stations,
                    int C, int *crews)
{
    const int N = p.N;
    const int cells = N * N;
    Sim s;
    s.p = p; s.C = C; s.K = K; s.cells = cells;
    s.nsub = (N + SUB_T - 1) / SUB_T;
    s.nbig = (N + BIG_T - 1) / BIG_T;

    int dev = 0, sms = 80;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    s.gridBlocks = sms * BLOCKS_PER_SM;
    if (s.gridBlocks > blocks_for(cells)) s.gridBlocks = blocks_for(cells);
    if (s.gridBlocks < 1) s.gridBlocks = 1;
    s.listBlocks = sms * LIST_BPS;
    if (s.listBlocks > s.gridBlocks) s.listBlocks = s.gridBlocks;

    // Stream-ordered allocations: freeing them at the end does not block,
    // and the pool keeps the memory instead of returning it to the driver.
    g_pool = cells >= POOL_MIN;
    cudaMemPool_t pool;
    if (g_pool && cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess) {
        unsigned long long keep = ~0ULL;
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep);
    }
    cudaStream_t st;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);

    const bool pin = PIN_HOST && cells >= (1 << 20);
    if (pin) {
        cudaHostRegister(fuel, cells, cudaHostRegisterDefault);
        cudaHostRegister((void *)elev, cells, cudaHostRegisterDefault);
    }
    const bool pinPts = PIN_HOST && (size_t)F * 8 >= (size_t)PIN_PTS_MIN;
    if (pinPts) cudaHostRegister((void *)fires, (size_t)F * 8, cudaHostRegisterDefault);

    dalloc(&s.state, cells, st);
    dalloc(&s.fuel, cells, st);
    dalloc(&s.elev, cells, st);
    dalloc(&s.wet, cells, st);
    int *listA, *listB;
    dalloc(&listA, (size_t)cells * sizeof(int), st);
    dalloc(&listB, (size_t)cells * sizeof(int), st);
    dalloc(&s.lists, 2 * sizeof(int *), st);
    dalloc(&s.ctl, sizeof(Ctl), st);
    int *d_pts = 0;
    size_t ptsInts = 2 * (size_t)F + 2 * (size_t)K + 3 * (size_t)C;
    dalloc(&d_pts, (ptsInts + 1) * sizeof(int), st);
    int *d_fires = d_pts, *d_st = d_pts + 2 * (size_t)F, *d_crews = d_st + 2 * (size_t)K;
    s.stations = d_st; s.crews = d_crews;
    s.sstamp = s.bstamp = 0;
    if (C > 0 && cells >= SPATIAL_MIN) {
        dalloc(&s.sstamp, (size_t)s.nsub * s.nsub * sizeof(int), st);
        dalloc(&s.bstamp, (size_t)s.nbig * s.nbig * sizeof(int), st);
        cudaMemsetAsync(s.sstamp, 0, (size_t)s.nsub * s.nsub * sizeof(int), st);
        cudaMemsetAsync(s.bstamp, 0, (size_t)s.nbig * s.nbig * sizeof(int), st);
    }

    cudaMemcpyAsync(s.fuel, fuel, cells, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(s.elev, elev, cells, cudaMemcpyHostToDevice, st);
    if (F) cudaMemcpyAsync(d_fires, fires, 2 * (size_t)F * sizeof(int), cudaMemcpyHostToDevice, st);
    if (K) cudaMemcpyAsync(d_st, stations, 2 * (size_t)K * sizeof(int), cudaMemcpyHostToDevice, st);
    if (C) cudaMemcpyAsync(d_crews, crews, 3 * (size_t)C * sizeof(int), cudaMemcpyHostToDevice, st);
    int *hl[2] = {listA, listB};
    cudaMemcpyAsync(s.lists, hl, sizeof(hl), cudaMemcpyHostToDevice, st);
    Ctl h = {F, 0, 0, 0, 0};
    cudaMemcpyAsync(s.ctl, &h, sizeof(Ctl), cudaMemcpyHostToDevice, st);
    cudaMemsetAsync(s.wet, 0, cells, st);

    init_grid_kernel<<<s.gridBlocks, BLOCK_SIZE, 0, st>>>(s.state, s.fuel, cells);
    int pts = F > K ? F : K;
    if (pts > 0)
        init_points_kernel<<<blocks_for(pts), BLOCK_SIZE, 0, st>>>(s.state, N, d_fires, F, d_st, K,
                                                                    listA);
    // the host copies above read hl and h, which live on this stack frame
    cudaStreamSynchronize(st);

    int done = 0;
    if (F > 0 || C > 0) {
#if GRAPH_STEPS > 0
        cudaGraphExec_t exec = 0;
        int chunk = GRAPH_STEPS < p.T ? GRAPH_STEPS : p.T;
        if (chunk >= 2) {
            cudaGraph_t graph;
            bool ok = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
            if (ok) {
                for (int k = 0; k < chunk; k++) launch_step(s, st);
                ok = cudaStreamEndCapture(st, &graph) == cudaSuccess;
                if (ok) {
                    ok = cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess;
                    cudaGraphDestroy(graph);
                }
            }
            if (!ok) { exec = 0; cudaGetLastError(); }
        }
        while (exec && p.T - done >= chunk) {
            cudaGraphLaunch(exec, st);
            done += chunk;
            // a fire with no crews cannot come back: stop once it is out
            if (C == 0 && p.T - done >= chunk) {
                Ctl c;
                cudaMemcpyAsync(&c, s.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                if (c.n == 0) { done = p.T; break; }
            }
        }
        if (exec) cudaGraphExecDestroy(exec);
#endif
        for (; done < p.T; done++) {
            launch_step(s, st);
            if (C == 0 && (done & 63) == 63) {
                Ctl c;
                cudaMemcpyAsync(&c, s.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                if (c.n == 0) break;
            }
        }
    }

    // ---- results ----
    const int nchunks = (cells + CHUNK - 1) / CHUNK;
    int *chunkCnt;
    dalloc(&chunkCnt, (size_t)nchunks * sizeof(int), st);
    finish_kernel<<<nchunks, BLOCK_SIZE, 0, st>>>(s.state, cells, chunkCnt, s.ctl);
    if (C > 0)
        cudaMemcpyAsync(crews, d_crews, 3 * (size_t)C * sizeof(int), cudaMemcpyDeviceToHost, st);
    Ctl fin;
    cudaMemcpyAsync(&fin, s.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    const int k = fin.dirty;
    if (k > 0 && (long long)k * COMPACT_DIV <= (long long)cells) {
        // few changed cells: copy them back as (index, state, fuel)
        uint8_t *dbuf, *hbuf;
        const size_t bytes = (size_t)k * 6;
        dalloc(&dbuf, bytes, st);
        hbuf = (uint8_t *)malloc(bytes);
        int *oIdx = (int *)dbuf;
        uint8_t *oSt = dbuf + (size_t)k * 4, *oFu = oSt + k;
        scan_kernel<<<1, 1024, 0, st>>>(chunkCnt, nchunks);
        compact_kernel<<<nchunks, BLOCK_SIZE, 0, st>>>(s.state, s.fuel, cells, chunkCnt, oIdx, oSt, oFu);
        cudaMemcpyAsync(hbuf, dbuf, bytes, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        const int *hIdx = (const int *)hbuf;
        const uint8_t *hSt = hbuf + (size_t)k * 4, *hFu = hSt + k;
        for (int j = 0; j < k; j++) {
            const int i = hIdx[j];
            state[i] = hSt[j];
            fuel[i] = hFu[j];
        }
        free(hbuf);
        dfree(dbuf, st);
    } else if (k > 0) {
        if (pin && PIN_OUT) cudaHostRegister(state, cells, cudaHostRegisterDefault);
        cudaMemcpyAsync(state, s.state, cells, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(fuel, s.fuel, cells, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        if (pin && PIN_OUT) cudaHostUnregister(state);
    }
    // k == 0: nothing ever burned, the host arrays are already the answer

    if (pinPts) cudaHostUnregister((void *)fires);
    if (pin) {
        cudaHostUnregister(fuel);
        cudaHostUnregister((void *)elev);
    }
    dfree(s.state, st); dfree(s.fuel, st); dfree(s.elev, st);
    dfree(s.wet, st); dfree(listA, st); dfree(listB, st);
    dfree(s.lists, st); dfree(s.ctl, st); dfree(d_pts, st);
    dfree(chunkCnt, st);
    if (s.sstamp) { dfree(s.sstamp, st); dfree(s.bstamp, st); }
    cudaStreamDestroy(st);
}
