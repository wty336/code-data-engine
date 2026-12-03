#ifndef ACME_TYPE_UTILS_APPLY_HH_
#define ACME_TYPE_UTILS_APPLY_HH_

#include <tuple>
#include <type_traits>
#include <utility>

namespace type_utils {

// Invoke `f` with the elements of `tuple` unpacked as arguments.
template <typename F, typename Tuple, std::size_t... I>
constexpr auto ApplyImpl(F&& f, Tuple&& tuple, std::index_sequence<I...>)
    -> decltype(std::forward<F>(f)(
        std::get<I>(std::forward<Tuple>(tuple))...)) {
  return std::forward<F>(f)(std::get<I>(std::forward<Tuple>(tuple))...);
}

template <typename F, typename Tuple>
constexpr auto Apply(F&& f,
                     Tuple&& tuple) -> decltype(ApplyImpl(
    std::forward<F>(f), std::forward<Tuple>(tuple),
    std::make_index_sequence<std::tuple_size_v<std::decay_t<Tuple>>>{})) {
  return ApplyImpl(
      std::forward<F>(f), std::forward<Tuple>(tuple),
      std::make_index_sequence<std::tuple_size_v<std::decay_t<Tuple>>>{});
}

}  // namespace type_utils

#endif  // ACME_TYPE_UTILS_APPLY_HH_
