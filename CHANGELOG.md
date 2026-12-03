# Changelog

## 0.1.1

- Repair covariance-only metric setup using `cholesky` to obtain the factor,
  without mutating the supplied covariance.
- Reject non-positive or non-integer `max_depth` with `ArgumentError` before
  evaluating the target, allocating work buffers or consuming randomness.
- Update the LogExpFunctions compatibility floor to 1.0.6; retain Julia 1.10
  support.
