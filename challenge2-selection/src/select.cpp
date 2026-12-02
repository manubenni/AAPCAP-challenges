#include "select.hpp"

#include <stdexcept>
#include <utility>

namespace sel {
namespace {

constexpr std::size_t kGroup = 5;

// Insertion sort of a[lo, hi). Used only on ranges of at most 5 elements,
// so it costs O(1) per call.
void insertion_sort(int* a, std::size_t lo, std::size_t hi) {
    for (std::size_t i = lo + 1; i < hi; ++i) {
        int x = a[i];
        std::size_t j = i;
        while (j > lo && a[j - 1] > x) {
            a[j] = a[j - 1];
            --j;
        }
        a[j] = x;
    }
}

int select_range(int* a, std::size_t lo, std::size_t hi, std::size_t k);

// Median of medians of a[lo, hi): sorts each group of 5, moves the group
// medians to the front of the range and selects their median recursively.
// The result is guaranteed to be greater than ~3n/10 and smaller than
// ~3n/10 of the elements, which is what makes the whole algorithm O(n).
int median_of_medians(int* a, std::size_t lo, std::size_t hi) {
    std::size_t groups = 0;
    for (std::size_t g = lo; g < hi; g += kGroup) {
        std::size_t end = (g + kGroup < hi) ? g + kGroup : hi;
        insertion_sort(a, g, end);
        std::size_t mid = g + (end - g - 1) / 2;
        std::swap(a[lo + groups], a[mid]);
        ++groups;
    }
    return select_range(a, lo, lo + groups, (groups - 1) / 2);
}

// Returns the element of rank k (0-indexed) in a[lo, hi).
// The outer loop replaces tail recursion on the partition, so the recursion
// depth is only that of the pivot selection: O(log n).
int select_range(int* a, std::size_t lo, std::size_t hi, std::size_t k) {
    while (true) {
        std::size_t n = hi - lo;
        if (n <= kGroup) {
            insertion_sort(a, lo, hi);
            return a[lo + k];
        }

        const int pivot = median_of_medians(a, lo, hi);

        // Three-way (Dutch national flag) partition:
        //   a[lo, lt) < pivot,  a[lt, gt) == pivot,  a[gt, hi) > pivot.
        // Handling the "== pivot" block explicitly makes the algorithm
        // correct and still linear in the presence of duplicates.
        std::size_t lt = lo, i = lo, gt = hi;
        while (i < gt) {
            if (a[i] < pivot) {
                std::swap(a[lt++], a[i++]);
            } else if (a[i] > pivot) {
                std::swap(a[i], a[--gt]);
            } else {
                ++i;
            }
        }

        const std::size_t n_less = lt - lo;
        const std::size_t n_less_eq = gt - lo;
        if (k < n_less) {
            hi = lt;
        } else if (k < n_less_eq) {
            return pivot;
        } else {
            k -= n_less_eq;
            lo = gt;
        }
    }
}

}  // namespace

int select_kth_inplace(int* a, std::size_t n, std::size_t k) {
    if (n == 0 || k < 1 || k > n) {
        throw std::out_of_range("select_kth: k must be in [1, n]");
    }
    return select_range(a, 0, n, k - 1);
}

int select_kth(const std::vector<int>& v, std::size_t k) {
    std::vector<int> copy(v);
    return select_kth_inplace(copy.data(), copy.size(), k);
}

}  // namespace sel
