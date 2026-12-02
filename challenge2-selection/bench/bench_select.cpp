// Google Benchmark suite for select_kth.
//
// Every benchmark copies the input once per iteration, because selection
// reorders the array: without the copy, later iterations would run on
// already-partitioned data. The copy is O(n) and is included for all
// algorithms alike (std::nth_element and std::sort get the same treatment),
// so the comparison stays fair.
//
// Inputs are drawn from a pool of distinct arrays, rotated across iterations.
// Re-running on the *same* array lets the CPU's branch predictor memorise the
// comparison outcomes for small n, which made times look up to ~5x faster
// than they really are (see README).
#include "select.hpp"

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

namespace {

constexpr std::uint32_t kSeed = 12345;  // fixed seed: reproducible runs

enum class Input { Random, Sorted, Reverse, FewDistinct, AllEqual };
enum class Rank { Min, Median, Max, Random };

std::vector<int> make_input(std::size_t n, Input kind, std::uint32_t seed = kSeed) {
    std::mt19937 rng(seed);
    std::vector<int> v(n);
    switch (kind) {
        case Input::Random: {
            std::uniform_int_distribution<int> d(0, 1 << 30);
            for (auto& x : v) x = d(rng);
            break;
        }
        case Input::Sorted:
            for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<int>(i);
            break;
        case Input::Reverse:
            for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<int>(n - i);
            break;
        case Input::FewDistinct: {
            std::uniform_int_distribution<int> d(0, 9);
            for (auto& x : v) x = d(rng);
            break;
        }
        case Input::AllEqual:
            std::fill(v.begin(), v.end(), 42);
            break;
    }
    return v;
}

// Up to 64 distinct inputs, capped at ~64 MiB of pool memory.
std::vector<std::vector<int>> make_pool(std::size_t n, Input kind) {
    std::size_t count = (std::size_t{1} << 24) / n;
    count = count < 1 ? 1 : (count > 64 ? 64 : count);
    std::vector<std::vector<int>> pool;
    for (std::size_t p = 0; p < count; ++p)
        pool.push_back(make_input(n, kind, kSeed + static_cast<std::uint32_t>(p)));
    return pool;
}

std::size_t make_rank(std::size_t n, Rank r) {
    switch (r) {
        case Rank::Min: return 1;
        case Rank::Median: return (n + 1) / 2;
        case Rank::Max: return n;
        case Rank::Random: {
            std::mt19937 rng(kSeed + 1);
            return std::uniform_int_distribution<std::size_t>(1, n)(rng);
        }
    }
    return 1;
}

template <Input I, Rank R>
void BM_Select(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const auto pool = make_pool(n, I);
    const std::size_t k = make_rank(n, R);
    std::vector<int> work(n);
    std::size_t next = 0;
    for (auto _ : state) {
        const auto& input = pool[next++ % pool.size()];
        std::copy(input.begin(), input.end(), work.begin());
        benchmark::DoNotOptimize(sel::select_kth_inplace(work.data(), n, k));
        benchmark::ClobberMemory();
    }
    state.SetComplexityN(state.range(0));
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
}

// Baseline: std::nth_element (introselect: quickselect with a fallback).
void BM_StdNthElement(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const auto pool = make_pool(n, Input::Random);
    const std::size_t k = make_rank(n, Rank::Median);
    std::vector<int> work(n);
    std::size_t next = 0;
    for (auto _ : state) {
        const auto& input = pool[next++ % pool.size()];
        std::copy(input.begin(), input.end(), work.begin());
        std::nth_element(work.begin(), work.begin() + (k - 1), work.end());
        benchmark::DoNotOptimize(work[k - 1]);
        benchmark::ClobberMemory();
    }
    state.SetComplexityN(state.range(0));
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
}

// Baseline: sort and index, O(n log n).
void BM_StdSort(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const auto pool = make_pool(n, Input::Random);
    const std::size_t k = make_rank(n, Rank::Median);
    std::vector<int> work(n);
    std::size_t next = 0;
    for (auto _ : state) {
        const auto& input = pool[next++ % pool.size()];
        std::copy(input.begin(), input.end(), work.begin());
        std::sort(work.begin(), work.end());
        benchmark::DoNotOptimize(work[k - 1]);
        benchmark::ClobberMemory();
    }
    state.SetComplexityN(state.range(0));
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
}

#define SIZES RangeMultiplier(4)->Range(1 << 4, 1 << 22)->Complexity(benchmark::oN)

// Effect of the requested rank on random data.
BENCHMARK(BM_Select<Input::Random, Rank::Random>)->Name("Select/random/k=random")->SIZES;
BENCHMARK(BM_Select<Input::Random, Rank::Min>)->Name("Select/random/k=min")->SIZES;
BENCHMARK(BM_Select<Input::Random, Rank::Median>)->Name("Select/random/k=median")->SIZES;
BENCHMARK(BM_Select<Input::Random, Rank::Max>)->Name("Select/random/k=max")->SIZES;

// Effect of the input distribution (k = median).
BENCHMARK(BM_Select<Input::Sorted, Rank::Median>)->Name("Select/sorted/k=median")->SIZES;
BENCHMARK(BM_Select<Input::Reverse, Rank::Median>)->Name("Select/reverse/k=median")->SIZES;
BENCHMARK(BM_Select<Input::FewDistinct, Rank::Median>)->Name("Select/few-distinct/k=median")->SIZES;
BENCHMARK(BM_Select<Input::AllEqual, Rank::Median>)->Name("Select/all-equal/k=median")->SIZES;

// Baselines on random data, k = median.
BENCHMARK(BM_StdNthElement)->Name("Baseline/std::nth_element")->SIZES;
BENCHMARK(BM_StdSort)->Name("Baseline/std::sort")
    ->RangeMultiplier(4)->Range(1 << 4, 1 << 22)->Complexity(benchmark::oNLogN);

}  // namespace

BENCHMARK_MAIN();
