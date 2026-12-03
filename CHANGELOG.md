# Changelog

## 0.1.2

- Support covariance-only metric setup with positive `UniformScaling` values
  such as `I` and `2I`, retaining their dimension-free representation. Reject
  non-positive values with `PosDefException`, as for matrix factorization.

## 0.1.1

- Repair covariance-only metric setup using `cholesky` to obtain the factor,
  without mutating the supplied covariance.
- Reject non-positive or non-integer `max_depth` with `ArgumentError` before
  evaluating the target, allocating work buffers or consuming randomness.
- Update the LogExpFunctions compatibility floor to 1.0.6; retain Julia 1.10
  support.
