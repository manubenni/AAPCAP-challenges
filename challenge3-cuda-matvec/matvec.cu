// Challenge 3: GPU acceleration of a reduced matrix–vector product.
//
//   result = sum_i sum_j A[i][j] * B[j]^3
//
// A is an n x n matrix with entries in {0, 1}, B a vector with entries in
// {0, 1, 2}, both stored as unsigned char. The computation is memory-bound:
// every byte of A is read exactly once, so the figure of merit is the
// achieved bandwidth compared with the GPU's peak.
//
// Four GPU versions are compared against a sequential CPU reference:
//   v0  one thread per row, launch <<<40, 32>>>    (original submission, race fixed)
//   v1  one thread per row, 256-thread blocks      (same kernel, better occupancy)
//   v2  one warp per row, coalesced byte loads     (memory access pattern fixed)
//   v3  one warp per row, 16-byte loads + __dp4a   (vectorised, 4 MACs per instr.)
//
// Build: nvcc -O3 -arch=sm_75 matvec.cu -o matvec      (sm_75 = Tesla T4)
// Run:   ./matvec [n] [repetitions]                    (defaults: 16384 20)

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call,       \
                         __FILE__, __LINE__, cudaGetErrorString(err_));       \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

using u64 = unsigned long long;

// ---------------------------------------------------------------------------
// CPU reference (same arithmetic as the original sequential version)
// ---------------------------------------------------------------------------
u64 cpu_reference(const uint8_t* a, const uint8_t* b, int n) {
    u64 total = 0;
    for (int i = 0; i < n; ++i) {
        u64 row = 0;
        for (int j = 0; j < n; ++j) {
            row += static_cast<u64>(a[static_cast<size_t>(i) * n + j]) * b[j] * b[j] * b[j];
        }
        total += row;
    }
    return total;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ u64 warp_sum(u64 v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// v0 / v1: each thread computes whole rows (grid-stride loop over rows).
// Neighbouring threads read addresses n bytes apart, so loads within a warp
// are not coalesced: each 32-byte memory transaction delivers 1 useful byte.
//
// The original submission also made *every* thread sum all of c[] into
// *result without synchronisation across blocks (a race condition). Here
// each thread accumulates privately and issues a single atomicAdd.
__global__ void row_per_thread(const uint8_t* __restrict__ a,
                               const uint8_t* __restrict__ b,
                               int n, u64* __restrict__ result) {
    u64 local = 0;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < n;
         row += blockDim.x * gridDim.x) {
        const uint8_t* r = a + static_cast<size_t>(row) * n;
        unsigned int s = 0;
        for (int j = 0; j < n; ++j) {
            unsigned int bj = b[j];
            s += r[j] * bj * bj * bj;
        }
        local += s;
    }
    atomicAdd(result, local);
}

// v2: one warp per row. Lane l reads bytes l, l+32, l+64, ... so a warp
// reads 32 consecutive bytes per step (coalesced). B^3 is precomputed once.
__global__ void row_per_warp(const uint8_t* __restrict__ a,
                             const uint8_t* __restrict__ b3,
                             int n, u64* __restrict__ result) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int n_warps = (gridDim.x * blockDim.x) >> 5;

    u64 local = 0;
    for (int row = warp; row < n; row += n_warps) {
        const uint8_t* r = a + static_cast<size_t>(row) * n;
        unsigned int s = 0;
        for (int j = lane; j < n; j += 32) {
            s += r[j] * b3[j];
        }
        local += s;
    }
    local = warp_sum(local);
    if (lane == 0) atomicAdd(result, local);
}

// v3: as v2, but each lane loads 16 bytes at once (uint4) and uses __dp4a,
// which computes a 4-way byte dot product plus accumulate in one instruction.
// A warp now reads 512 contiguous bytes per step. Requires n % 16 == 0.
__global__ void row_per_warp_dp4a(const uint8_t* __restrict__ a,
                                  const uint8_t* __restrict__ b3,
                                  int n, u64* __restrict__ result) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int n_warps = (gridDim.x * blockDim.x) >> 5;
    const int n_vec = n / 16;
    const uint4* bv = reinterpret_cast<const uint4*>(b3);

    u64 local = 0;
    for (int row = warp; row < n; row += n_warps) {
        const uint4* r = reinterpret_cast<const uint4*>(a + static_cast<size_t>(row) * n);
        unsigned int s = 0;
        for (int j = lane; j < n_vec; j += 32) {
            const uint4 x = r[j];
            const uint4 y = __ldg(&bv[j]);
            s = __dp4a(x.x, y.x, s);
            s = __dp4a(x.y, y.y, s);
            s = __dp4a(x.z, y.z, s);
            s = __dp4a(x.w, y.w, s);
        }
        local += s;
    }
    local = warp_sum(local);
    if (lane == 0) atomicAdd(result, local);
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct Timing {
    float ms;
    u64 value;
};

template <typename Launch>
Timing time_kernel(Launch launch, u64* d_result, int reps) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm-up run (not timed).
    CUDA_CHECK(cudaMemset(d_result, 0, sizeof(u64)));
    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float total_ms = 0.0f;
    u64 value = 0;
    for (int r = 0; r < reps; ++r) {
        CUDA_CHECK(cudaMemset(d_result, 0, sizeof(u64)));
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        total_ms += ms;
        CUDA_CHECK(cudaMemcpy(&value, d_result, sizeof(u64), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return {total_ms / reps, value};
}

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 16384;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 20;
    if (n <= 0 || n % 16 != 0) {
        std::fprintf(stderr, "n must be a positive multiple of 16\n");
        return EXIT_FAILURE;
    }
    const size_t bytes_a = static_cast<size_t>(n) * n;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    // CUDA 13 removed cudaDeviceProp::memoryClockRate; the attribute query
    // works on every CUDA version.
    int mem_clock_khz = 0, bus_width_bits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, 0));
    const double peak_gbs = 2.0 * mem_clock_khz * (bus_width_bits / 8) / 1.0e6;
    std::printf("Device: %s, %d SMs, peak memory bandwidth %.1f GB/s\n",
                prop.name, prop.multiProcessorCount, peak_gbs);
    std::printf("n = %d (matrix: %.1f MB), %d timed repetitions per kernel\n\n",
                n, bytes_a / 1.0e6, reps);

    // Host data. A fast xorshift generator with a fixed seed replaces rand():
    // reproducible, and initialisation takes well under a second instead of ~5 s.
    std::vector<uint8_t> h_a(bytes_a), h_b(n), h_b3(n);
    uint64_t state = 0x9E3779B97F4A7C15ull;
    auto next = [&state]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    for (size_t i = 0; i < bytes_a; ++i) h_a[i] = static_cast<uint8_t>(next() & 1u);
    for (int j = 0; j < n; ++j) {
        h_b[j] = static_cast<uint8_t>(next() % 3u);
        h_b3[j] = static_cast<uint8_t>(h_b[j] * h_b[j] * h_b[j]);
    }

    // CPU reference.
    auto t0 = std::chrono::steady_clock::now();
    const u64 expected = cpu_reference(h_a.data(), h_b.data(), n);
    const double cpu_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // Device data: explicit allocation and copies, so that kernel timings do not
    // include on-demand page migration (as they did with cudaMallocManaged).
    uint8_t *d_a, *d_b, *d_b3;
    u64* d_result;
    CUDA_CHECK(cudaMalloc(&d_a, bytes_a));
    CUDA_CHECK(cudaMalloc(&d_b, n));
    CUDA_CHECK(cudaMalloc(&d_b3, n));
    CUDA_CHECK(cudaMalloc(&d_result, sizeof(u64)));

    cudaEvent_t c0, c1;
    CUDA_CHECK(cudaEventCreate(&c0));
    CUDA_CHECK(cudaEventCreate(&c1));
    CUDA_CHECK(cudaEventRecord(c0));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes_a, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b3, h_b3.data(), n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(c1));
    CUDA_CHECK(cudaEventSynchronize(c1));
    float h2d_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, c0, c1));

    const int threads = 256;
    const int warps_per_block = threads / 32;
    const int blocks_rows = (n + threads - 1) / threads;
    const int blocks_warps = (n + warps_per_block - 1) / warps_per_block;

    struct Row {
        const char* name;
        Timing t;
    };
    std::vector<Row> rows;
    rows.push_back({"v0 thread/row <<<40,32>>>", time_kernel([&] {
        row_per_thread<<<40, 32>>>(d_a, d_b, n, d_result);
    }, d_result, reps)});
    rows.push_back({"v1 thread/row, 256 thr/blk", time_kernel([&] {
        row_per_thread<<<blocks_rows, threads>>>(d_a, d_b, n, d_result);
    }, d_result, reps)});
    rows.push_back({"v2 warp/row, coalesced", time_kernel([&] {
        row_per_warp<<<blocks_warps, threads>>>(d_a, d_b3, n, d_result);
    }, d_result, reps)});
    rows.push_back({"v3 warp/row, uint4 + dp4a", time_kernel([&] {
        row_per_warp_dp4a<<<blocks_warps, threads>>>(d_a, d_b3, n, d_result);
    }, d_result, reps)});

    std::printf("%-30s %12s %10s %10s %8s  %s\n",
                "version", "time (ms)", "speedup", "GB/s", "% peak", "check");
    std::printf("%-30s %12.3f %10s %10s %8s  %s\n", "CPU sequential", cpu_ms, "1.0x", "-", "-", "ref");
    bool all_ok = true;
    for (const auto& r : rows) {
        const bool ok = r.t.value == expected;
        all_ok = all_ok && ok;
        const double gbs = bytes_a / (r.t.ms * 1.0e6);
        std::printf("%-30s %12.3f %9.1fx %10.1f %7.1f%%  %s\n", r.name, r.t.ms,
                    cpu_ms / r.t.ms, gbs, 100.0 * gbs / peak_gbs, ok ? "OK" : "MISMATCH");
    }
    std::printf("\nHost-to-device copy of the inputs: %.3f ms\n", h2d_ms);
    std::printf("Result: %llu\n", expected);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_b3));
    CUDA_CHECK(cudaFree(d_result));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
