// Deterministic linear-time selection (Blum–Floyd–Pratt–Rivest–Tarjan,
// "median of medians").
//
// select_kth returns the k-th smallest element (1-indexed, as in CLRS:
// k = 1 is the minimum, k = n is the maximum) in O(n) worst-case time.
#pragma once

#include <cstddef>
#include <vector>

namespace sel {

// Reorders a[0..n) and returns its k-th smallest element.
// Throws std::out_of_range if n == 0 or k is not in [1, n].
int select_kth_inplace(int* a, std::size_t n, std::size_t k);

// Same as above, on a copy of the input (the input is left untouched).
int select_kth(const std::vector<int>& v, std::size_t k);

}  // namespace sel
