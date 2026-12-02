# AAPCAP challenges: linear-time selection and CUDA acceleration

Two course assignments ("challenges") from the **AAPCAP** course, by **Manuela Benini** and **Bongiorni**.
The repository has been reworked after the course: the code was moved out of the
notebooks, bugs found during the review were fixed, correctness tests were added,
and the benchmarks were redone so that they measure what they claim to measure.
The original Colab submissions are preserved in the git history (commit `10bc981`).

| | Topic | Language | Key result |
|---|---|---|---|
| [Challenge 2](#challenge-2--linear-time-selection-median-of-medians) | Deterministic selection (BFPRT, *median of medians*) | C++17, Google Benchmark | Linear time confirmed empirically (≈36 ns/element, flat from 2¹² to 2²² elements) |
| [Challenge 3](#challenge-3--gpu-matrixvector-reduction-in-cuda) | Matrix–vector reduction on GPU | CUDA | Race condition in the reduction fixed; four kernels compared against the memory-bandwidth bound |

```
challenge2-selection/
  include/select.hpp        public API
  src/select.cpp            implementation
  tests/test_select.cpp     correctness tests (run under ASan + UBSan)
  bench/bench_select.cpp    Google Benchmark suite
  results/                  benchmark JSON + plots
  challenge2_colab.ipynb    runs everything on Colab
challenge3-cuda-matvec/
  matvec.cu                 CPU reference + 4 GPU kernels + timing harness
  challenge3_colab.ipynb    runs everything on a Colab T4
scripts/plot_challenge2.py
```

---

## Challenge 2 — Linear-time selection (median of medians)

**Problem.** Given an unsorted array of *n* integers and a rank *k* (1 ≤ k ≤ n), return the
*k*-th smallest element in **O(n) worst-case** time.

**Approach.** Blum–Floyd–Pratt–Rivest–Tarjan selection:

1. Split the array into groups of 5 and sort each group (insertion sort, O(1) per group).
2. Recursively select the median of the ⌈n/5⌉ group medians and use it as the pivot.
   This pivot is guaranteed to have at least ≈3n/10 elements on each side.
3. Three-way partition around the pivot (`< pivot`, `== pivot`, `> pivot`) and continue in
   the one part that contains rank *k*.

The recurrence T(n) ≤ T(n/5) + T(7n/10) + O(n) gives T(n) = O(n). The implementation works
in place, turns the tail recursion on the partition into a loop (recursion depth O(log n)),
and allocates no memory apart from the caller's copy of the input.

### What changed compared to the original submission

| Issue in the original | Fix |
|---|---|
| Elements equal to the pivot were not handled: with repeated values the left part was undersized, which caused a **stack buffer overflow and a crash** (found with AddressSanitizer). On distinct values the original was correct (100,500 out of 100,500 test cases). | Three-way (Dutch national flag) partition; correct for any number of duplicates, including an all-equal array. |
| Variable-length arrays on the stack (`int v[dim]`), which are not standard C++ and can overflow the stack on large inputs. | In-place algorithm on a single buffer. |
| No correctness tests. | 225,962 checks against a fully sorted copy: every rank for every size 1–300 over five distributions, sampled ranks up to n ≈ 10⁶, invalid ranks. Run with ASan + UBSan. |
| Two benchmarks were wrong: one passed the *position* of the maximum instead of its rank; the "median" one copied the vector before filling it (all zeros) and could read an uninitialised index. | Inputs and ranks are generated explicitly (`k = 1`, median, `n`, random). |
| `srand(time(nullptr))`: non-reproducible runs. | Fixed seeds. |

### Benchmark methodology

* Google Benchmark, `-O2`, 3 repetitions per point (the mean is reported), n from 2⁴ to 2²².
* Selection reorders the array, so each iteration copies the input first. The copy is done for
  every algorithm, baselines included.
* **Branch-predictor pitfall.** The first version of the suite reused the same array in
  every iteration. For n ≲ 2,000 the CPU's branch predictor learned the comparison outcomes,
  and `std::sort` appeared ~5× faster than it really is (8 vs 44 ns/element at n = 1024).
  The suite now cycles through a pool of up to 64 distinct inputs.
* Machine: 2-core Intel Xeon @ 2.1 GHz (KVM virtual machine), GCC 13.3.

### Results

![Median of medians vs std::nth_element and std::sort](challenge2-selection/results/select_vs_baselines.png)

Time per element is flat for median of medians from n ≈ 2¹² up to 4·10⁶ (Google Benchmark's
O(N) fit: RMS error 2–9 % across ranks), which is the empirical signature of linear time.
`std::sort` grows like log n, as expected.

`std::nth_element` (introselect) is about **3.5× faster** in practice (≈10 vs ≈36 ns/element).
This is the classic trade-off: median of medians pays a large constant for its worst-case
guarantee, while quickselect has a good average case and falls back to a guaranteed algorithm
only when needed.

![Median of medians across input distributions](challenge2-selection/results/select_by_input.png)

| Input (k = median, n = 2²²) | Time | ns / element |
|---|---:|---:|
| random | 150 ms | 35.9 |
| 10 distinct values | 78 ms | 18.6 |
| sorted | 53 ms | 12.7 |
| reverse sorted | 36 ms | 8.5 |
| all equal | 15 ms | 3.7 |

The rank requested (min, median, max, random) changes the time by less than 10 %. Inputs with
many duplicates are *faster*, because the `== pivot` block removes many elements at once.
Sorted and reverse-sorted inputs are fast but oscillate between consecutive sizes. The
oscillation depends on how the groups of 5 line up with the sorted runs; we did not
investigate it further. It stays bounded, so the time remains linear.

### Run it

```bash
cd challenge2-selection
make test                                   # correctness tests
make bench BENCHMARK_DIR=/path/to/benchmark # writes results/benchmark.json
make plot                                   # regenerates the two PNGs
```

Or open [`challenge2_colab.ipynb`](challenge2-selection/challenge2_colab.ipynb) in Colab.

---

## Challenge 3 — GPU matrix–vector reduction in CUDA

**Problem.** For an *n × n* matrix *A* with entries in {0, 1} and a vector *B* with entries in
{0, 1, 2} (both `unsigned char`, n = 16384), compute

  result = Σᵢ Σⱼ A[i][j] · B[j]³

on the GPU and compare it with a sequential CPU version.

The matrix is 268 MB and every byte is read once, so the kernel is **memory-bound**. On a
Tesla T4 (peak 320 GB/s) the lower bound is ≈0.84 ms. Achieved bandwidth is therefore the right
figure of merit, and the harness reports it for every kernel.

### What changed compared to the original submission

| Issue in the original | Fix |
|---|---|
| **Race condition:** after computing its rows, *every* thread summed the whole `c[]` array into `*result`, with no synchronisation between blocks. The output was right on the submitted run by chance. | Each thread (v0–v1) or warp (v2–v3) accumulates privately and issues one `atomicAdd` on a 64-bit counter. |
| Uncoalesced accesses: thread *t* reads row *t*, so the 32 threads of a warp touch addresses 16 KB apart. | One warp per row (v2–v3): lanes read consecutive bytes. |
| `<<<40, 32>>>` launch: one warp per block and 1,280 threads on a GPU with 40 SMs × 1,024 threads. | 256-thread blocks, one row per warp. |
| `cudaMallocManaged` without prefetch: the timed region included page migration of the 268 MB matrix. | Explicit `cudaMalloc` + `cudaMemcpy`; the copy is timed separately. |
| No error checking, deprecated `cudaThreadSynchronize`, `printf("%d")` on `long`, single timed run. | `CUDA_CHECK` on every call, warm-up plus 20 timed repetitions, result checked against the CPU on every run. |
| Input initialisation with `rand()` took ~5 s. | Seeded xorshift generator. |

### Kernels

| Version | Mapping | Loads | Notes |
|---|---|---|---|
| v0 | 1 thread per row, `<<<40,32>>>` | 1 byte, uncoalesced | original launch configuration, race fixed |
| v1 | 1 thread per row, 256 threads/block | 1 byte, uncoalesced | same kernel, better occupancy |
| v2 | 1 warp per row | 1 byte, coalesced | B³ precomputed once |
| v3 | 1 warp per row | 16 bytes (`uint4`), coalesced | `__dp4a`: 4-way byte dot product per instruction |

### Results

Original submission, Tesla T4 on Colab: CPU 937.8 ms, GPU 58.7 ms (16× speedup). That is
≈4.6 GB/s, **1.4 % of peak bandwidth**, and the timing includes managed-memory page migration.

<!-- Results of the reworked kernels: paste the table printed by `make run` (results/t4_output.txt). -->

### Run it

```bash
cd challenge3-cuda-matvec
make            # nvcc -O3 -arch=sm_75 (Tesla T4)
make run        # n = 16384, 20 repetitions; writes results/t4_output.txt
```

Or open [`challenge3_colab.ipynb`](challenge3-cuda-matvec/challenge3_colab.ipynb) in Colab with a T4 runtime.

---

## Credits

The Colab setup for Google Benchmark in Challenge 2 was adapted from material provided with the
course by Samuele Moscatelli and Moreno Giussani. Released under the [MIT License](LICENSE).
