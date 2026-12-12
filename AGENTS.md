# Coding Guidelines

## C++ Style

- Use Abseil container algorithms (`absl::c_*` from
  `<absl/algorithm/container.h>`) instead of `std::ranges` algorithms/views.
- In classes, use a bit more verbose and precise naming for member variables and
  functions, e.g. `is_stopping_` instead of `stopping_` and
  `WakeAllVisitWorkers()` instead of `Notify()`.
- Use `_count` for counts (e.g. `active_waiters_count`), `_index` for indices,
  and `is_` for boolean predicates (unless inappropriate).

## Testing

- NEVER change production code solely to support tests (e.g. exposing private
  members/constants as `public`, adding test-only functions, or adding friend
  declarations). Test only public interfaces; if something cannot be tested
  through the public interface, do not test it.
