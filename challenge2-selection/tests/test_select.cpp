// Correctness tests: every result is checked against a fully sorted copy.
#include "select.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

static int failures = 0;
static int checks = 0;

static void check_all_ranks(const std::vector<int>& v, const char* name) {
    std::vector<int> sorted(v);
    std::sort(sorted.begin(), sorted.end());
    for (std::size_t k = 1; k <= v.size(); ++k) {
        ++checks;
        int got = sel::select_kth(v, k);
        if (got != sorted[k - 1]) {
            ++failures;
            std::printf("FAIL [%s] n=%zu k=%zu: got %d, expected %d\n",
                        name, v.size(), k, got, sorted[k - 1]);
            return;
        }
    }
}

static void check_some_ranks(const std::vector<int>& v, std::mt19937& rng,
                             const char* name) {
    std::vector<int> sorted(v);
    std::sort(sorted.begin(), sorted.end());
    const std::size_t n = v.size();
    std::vector<std::size_t> ks = {1, 2, n / 2, (n + 1) / 2, n - 1, n};
    std::uniform_int_distribution<std::size_t> pick(1, n);
    for (int t = 0; t < 20; ++t) ks.push_back(pick(rng));
    for (std::size_t k : ks) {
        if (k < 1 || k > n) continue;
        ++checks;
        int got = sel::select_kth(v, k);
        if (got != sorted[k - 1]) {
            ++failures;
            std::printf("FAIL [%s] n=%zu k=%zu: got %d, expected %d\n",
                        name, n, k, got, sorted[k - 1]);
            return;
        }
    }
}

int main() {
    std::mt19937 rng(42);

    // Exhaustive over k for every small size, with several distributions.
    for (std::size_t n = 1; n <= 300; ++n) {
        std::vector<int> v(n);

        std::uniform_int_distribution<int> wide(-1000000, 1000000);
        for (auto& x : v) x = wide(rng);
        check_all_ranks(v, "random");

        std::uniform_int_distribution<int> narrow(0, 3);  // many duplicates
        for (auto& x : v) x = narrow(rng);
        check_all_ranks(v, "duplicates");

        std::fill(v.begin(), v.end(), 7);
        check_all_ranks(v, "all-equal");

        for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<int>(i);
        check_all_ranks(v, "sorted");

        std::reverse(v.begin(), v.end());
        check_all_ranks(v, "reverse");
    }

    // Large inputs: a sample of ranks.
    for (std::size_t n : {1000u, 4097u, 100000u, 1000003u}) {
        std::vector<int> v(n);
        std::uniform_int_distribution<int> wide(-1000000000, 1000000000);
        for (auto& x : v) x = wide(rng);
        check_some_ranks(v, rng, "large-random");
        std::uniform_int_distribution<int> narrow(0, 9);
        for (auto& x : v) x = narrow(rng);
        check_some_ranks(v, rng, "large-duplicates");
    }

    // Input must not be modified by select_kth.
    {
        std::vector<int> v = {5, 3, 9, 1, 7, 2, 8};
        std::vector<int> before(v);
        sel::select_kth(v, 4);
        ++checks;
        if (v != before) {
            ++failures;
            std::printf("FAIL: select_kth modified its input\n");
        }
    }

    // Invalid ranks must throw.
    auto expect_throw = [&](const std::vector<int>& v, std::size_t k) {
        ++checks;
        try {
            sel::select_kth(v, k);
            ++failures;
            std::printf("FAIL: expected out_of_range for n=%zu k=%zu\n", v.size(), k);
        } catch (const std::out_of_range&) {
        }
    };
    expect_throw({}, 1);
    expect_throw({1, 2, 3}, 0);
    expect_throw({1, 2, 3}, 4);

    std::printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
