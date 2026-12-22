# Changelog

## 0.1.4

- Support replacing the metric or target on a returned state. Replacing only
  `scale` or only `squared_scale` now derives the other one again. Before, the
  sampler kept the old counterpart and drew from the wrong distribution without
  a warning. Replacing `posterior` recomputes the log density and gradient
  cached at the current draw. Overwriting an array in place still goes unnoticed.

## 0.1.3

- Require a writable strided `Float64` position vector so the saved draw
  retains the precision of the sampler. Convert other inputs once with
  `Vector{Float64}(position)`.
- Reject a position that differs from the cached draw before consuming
  randomness. Restart from a fresh state to use a different starting point.
- Stop and report a divergence on nonfinite energy changes even when
  `min_dhamiltonian=-Inf` disables the finite cutoff.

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
