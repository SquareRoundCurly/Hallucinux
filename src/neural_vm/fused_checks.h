#pragma once

// Ordered FP64 predicates for input-domain proofs and state validation.
// Every lane is tested. Vectorization changes neither row sums nor tolerances.
#include <cmath>
#include <limits>
#include <cstddef>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

namespace checks {
enum class Domain { nonnegative, binary, integer };
// The supported model's addresses, counters and type IDs fit in this
// interval. The full graph handles inputs beyond the guarded domain.
constexpr double scalar_limit=1073741824.;

template<Domain D> inline bool scalar(const double* x, std::size_t n, double maximum) {
    for (std::size_t i=0; i<n; ++i) {
        double a=x[i];
        if constexpr (D == Domain::binary) {
            if (!(a==0 || a==1)) return false;
        } else if constexpr (D == Domain::integer) {
            if (!(a>=0 && a<=maximum && std::trunc(a)==a)) return false;
        } else if (!(a>=0 && a<=scalar_limit)) return false;
    }
    return true;
}

#if defined(__x86_64__) && defined(__GNUC__)
template<Domain D> __attribute__((target("avx2")))
bool vectorized(const double* x, std::size_t n, double maximum) {
    const auto zero=_mm256_setzero_pd();
    const auto upper=_mm256_set1_pd(D==Domain::integer ? maximum : scalar_limit);
    auto valid=_mm256_cmp_pd(zero,zero,_CMP_EQ_OQ);
    std::size_t i=0;
    for (; i+4<=n; i+=4) {
        auto a=_mm256_loadu_pd(x+i);
        __m256d ok;
        if constexpr (D==Domain::binary) {
            ok=_mm256_or_pd(_mm256_cmp_pd(a,zero,_CMP_EQ_OQ),
                            _mm256_cmp_pd(a,_mm256_set1_pd(1.),_CMP_EQ_OQ));
        } else {
            ok=_mm256_and_pd(_mm256_cmp_pd(a,zero,_CMP_GE_OQ),
                             _mm256_cmp_pd(a,upper,_CMP_LE_OQ));
            if constexpr (D==Domain::integer) {
                auto rounded=_mm256_round_pd(a,_MM_FROUND_TO_ZERO|_MM_FROUND_NO_EXC);
                ok=_mm256_and_pd(ok,_mm256_cmp_pd(a,rounded,_CMP_EQ_OQ));
            }
        }
        valid=_mm256_and_pd(valid,ok);
    }
    return _mm256_movemask_pd(valid)==15 && scalar<D>(x+i,n-i,maximum);
}
#endif

template<Domain D> inline bool valid(const double* x, std::size_t n,
                                    double maximum=std::numeric_limits<double>::max()) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (__builtin_cpu_supports("avx2")) return vectorized<D>(x,n,maximum);
#endif
    return scalar<D>(x,n,maximum);
}
} // namespace checks

extern "C" int neural_integral(const double* x, std::size_t n, double maximum) noexcept {
    if (!std::isfinite(maximum)) return 0;
    if (maximum==1) return n==0 || (x && checks::valid<checks::Domain::binary>(x,n));
    return n==0 || (x && checks::valid<checks::Domain::integer>(x,n,maximum));
}
