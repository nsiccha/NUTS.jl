module NUTS

using LinearAlgebra, Random, LogExpFunctions

export nuts!!

"""
    nuts!!(state)

Take one No-U-Turn Sampler transition with multinomial sampling and the strict
generalized no-u-turn criterion. Return the updated state.

The input is a named tuple containing `rng`, `posterior`, `stepsize` and a
writable `position::StridedVector{Float64}` (for example, a vector or a column
view). This buffer holds both the starting point and the returned draw.
The target implements [`NUTS.log_density_gradient!`](@ref).

Supply `scale` and `squared_scale` together, with
`squared_scale = scale * scale'`. The sampler uses `ldiv!` with `scale'` to
transform momentum and `mul!` with `squared_scale` to compute velocity.
The identity pair `scale=I, squared_scale=I` is a complete configuration.
When only `squared_scale` is supplied, the sampler derives its factor using
Cholesky factorization for matrices or a scalar square root for a positive
`UniformScaling` such as `2I`, without materializing a matrix.

Optional controls are the positive integer `max_depth=10` and
`min_dhamiltonian=-1000.0`. A change in negative Hamiltonian below this
threshold or a nonfinite change stops the trajectory as divergent.
Set `min_dhamiltonian=-Inf` to disable the cutoff for finite changes.
The returned state initializes and reuses internal work arrays. Keep the
position dimension and storage depth fixed while reusing that state.

The target and metric may be replaced on a returned state. Replacing only
`scale` or only `squared_scale` derives the other one again, and replacing both
uses the supplied pair. Replacing the target evaluates its log density once at
the current draw. Replacements are recognized by object identity, so
overwriting the entries of an array in the state goes unnoticed.

Copy `state.position` to retain the draw. The returned `current` phase point
caches its `log_density` and `log_density_gradient`. Editing the position before
reuse raises `ArgumentError`. To restart, supply a fresh input tuple with the
new position and no cached state.
Transition diagnostics are `divergent`, `accept_prob` (the mean integration
acceptance probability) and `n_leapfrog` (the number of integration steps).
This function does not adapt the step size or metric.
"""
function nuts!! end

"""
    NUTS.log_density_gradient!(posterior, position, gradient)

Return the scalar log density at `position` and overwrite every entry of
`gradient` with its derivative in the same coordinates. Define a method for
your target type. A position-independent normalization constant may be omitted.

The current sampler allocates internal position and gradient buffers as
`Vector{Float64}`. A target in transformed coordinates must include the
appropriate log-Jacobian term and its derivative.
"""
function log_density_gradient! end

"A square root of x, e.g. `cholesky(x).L`."
msqrt(x) = cholesky(x).L
msqrt(x::UniformScaling) = begin
    isposdef(x) || throw(PosDefException(1))
    # `sqrt(I)` has another type than `I`, so a reused state would change type.
    x isa UniformScaling{Bool} ? x : sqrt(x)
end
"The square of x, i.e. `x * x'`."
square(x) = x * x'

@inline half_kick!(point, stepsize) = @. point.momentum += .5 * stepsize * point.log_density_gradient
leapfrog!!(point, cfg) = begin
    half_kick!(point, cfg.stepsize)
    point.position .+= cfg.stepsize .* mul!(point.velocity, cfg.squared_scale, point.momentum)
    point = log_density_gradient!!(point, cfg.posterior)
    half_kick!(point, cfg.stepsize)
    hamiltonian!!(point, cfg.squared_scale)
end
log_density_gradient!!(point, posterior) = merge(point, (;
    log_density=log_density_gradient!(posterior, point.position, point.log_density_gradient)))
"Update the velocity and total energy after a change in momentum or density."
hamiltonian!!(point, squared_scale) = begin
    mul!(point.velocity, squared_scale, point.momentum)
    merge(point, (;hamiltonian=-point.log_density + .5 * dot(point.velocity, point.momentum)))
end

proposal(dimension) = (;
    position=zeros(dimension),
    log_density=0.,
    log_density_gradient=zeros(dimension)
)
phase_point(d::Integer) = merge(proposal(d), mv(d), (;hamiltonian=0.))
phase_point(state::NamedTuple) = begin
    rv = phase_point(length(state.position))
    rv.position .= state.position
    log_density_gradient!!(rv, state.posterior)
end
trajectory(d::Int) = trajectory(zeros(d), zeros(d))
trajectory(bwd, fwd) = (;bwd, fwd)
mv(momentum, velocity) = (;momentum, velocity)
mv(d::Int) = mv(zeros(d), zeros(d))
@inline copy!!(x, y::Real) = y
@inline copy!!(x::AbstractArray, y::AbstractArray) = copy!(x, y)
@inline @generated copy!!(x::T1, y::T2) where {T1,T2<:NamedTuple} = :(
    merge(x, (;$([:($(Meta.quot(name))=>copy!!(x.$name, y.$name)) for name in fieldnames(T2) if name in fieldnames(T1)]...)))
)
tree(dimension) = (;
    log_weight=trajectory(-Inf,-Inf),
    bwd=mv(dimension),
    bwd_fwd=mv(dimension),
    summed_momentum=trajectory(dimension),
)
trees(dimension, max_depth) = [tree(dimension) for _ in 1:(max_depth + 1)]
function set_log_weight!(trees, depth; bwd=trees[depth].log_weight.bwd,
                         fwd=trees[depth].log_weight.fwd)
    trees[depth] = merge(trees[depth], (;log_weight=trajectory(bwd, fwd)))
end
# One scratch proposal per depth, followed by the selected draw.
proposals(dimension, max_depth) = [proposal(dimension) for _ in 1:(max_depth + 1)]
swapproposal!(state, i, j=length(state.proposals)) = begin
    state.proposals[i], state.proposals[j] = state.proposals[j], state.proposals[i]
end
nuts!!(state) = begin
    state.position isa StridedVector{Float64} ||
        throw(ArgumentError("position must be a writable strided Float64 vector. " *
                            "Use Vector{Float64}(position) to copy the starting point."))
    if hasproperty(state, :current) && !isequal(state.position, state.current.position)
        throw(ArgumentError("position differs from the cached draw. " *
                            "To restart, pass a fresh state with the new position and no cached work buffers."))
    end
    dimension = length(state.position)
    hasproperty(state, :max_depth) || (state = merge(state, (;max_depth=10)))
    hasproperty(state, :min_dhamiltonian) || (state = merge(state, (;min_dhamiltonian=-1000.)))
    state.max_depth isa Integer && state.max_depth > 0 ||
        throw(ArgumentError("max_depth must be a positive integer"))
    hasproperty(state, :first) || (state = merge(state, (;first=phase_point(dimension))))
    hasproperty(state, :current) || (state = merge(state, (;current=phase_point(state))))
    hasproperty(state, :trees) || (state = merge(state, (;trees=trees(dimension, state.max_depth))))
    hasproperty(state, :proposals) || (state = merge(state, (;proposals=proposals(dimension, state.max_depth))))
    if !hasproperty(state, :scale)
        state = merge(state, (;scale=hasproperty(state, :squared_scale) ? msqrt(state.squared_scale) : I))
    end
    hasproperty(state, :squared_scale) || (state = merge(state, (;squared_scale=square(state.scale))))
    # Replacing one half of the metric makes the other one stale. Each branch calls
    # `transition!!` itself, because a derived half can change the type of the state.
    if hasproperty(state, :cached_inputs)
        new_scale = state.scale !== state.cached_inputs.scale
        new_squared_scale = state.squared_scale !== state.cached_inputs.squared_scale
        new_scale && !new_squared_scale &&
            return transition!!(merge(state, (;squared_scale=square(state.scale))))
        new_squared_scale && !new_scale &&
            return transition!!(merge(state, (;scale=msqrt(state.squared_scale))))
    end
    transition!!(state)
end
transition!!(state) = begin
    if hasproperty(state, :cached_inputs) && state.posterior !== state.cached_inputs.posterior
        # `first` is free between transitions. Evaluating there keeps the cached
        # draw intact if the new target throws.
        point = log_density_gradient!!(copy!!(state.first, (;state.position)), state.posterior)
        state = merge(state, (;current=point, first=state.current))
    end
    # The objects that the cached density and the metric pair belong to.
    state = merge(state, (;cached_inputs=(;state.posterior, state.scale, state.squared_scale)))
    randn!(state.rng, state.current.momentum)
    ldiv!(state.scale', state.current.momentum)
    state = merge(state, (;current=hamiltonian!!(state.current, state.squared_scale)))
    state = merge(state, (;init_hamiltonian=state.current.hamiltonian))
    state = merge(state, (;first=copy!!(state.first, state.current)))
    state.first.momentum .*= -1
    state.first.velocity .*= -1
    state = merge(state, (;n_leapfrog=0, may_sample=true, may_continue=true,
                          divergent=false, sum_metro_prob=0.))
    state.proposals[end] = copy!!(state.proposals[end], state.current)
    set_log_weight!(state.trees, 1; fwd=0.)
    for depth in 1:state.max_depth
        state = nuts_finish_tree!!(state, depth, rand(state.rng, Bool))
        state.may_sample || break
        tree = state.trees[depth]
        randbernoullilog(state.rng, tree.log_weight.fwd - tree.log_weight.bwd) && swapproposal!(state, depth)
        state.may_continue || break
    end
    state = merge(state, (;current=copy!!(state.current, state.proposals[end])))
    state.position .= state.current.position
    merge(state, (;accept_prob=state.sum_metro_prob / state.n_leapfrog))
end
randbernoullilog(rng, logprob) = logprob > 0 ? true : -randexp(rng) < logprob
projection(momentum, velocity) = dot(momentum, velocity)
# `dot` over a lazy sum would iterate without SIMD.
@inline projection((a, b)::NTuple{2,AbstractVector}, velocity) = begin
    rv = 0.
    @inbounds @simd for i in eachindex(a, b, velocity)
        rv += (a[i] + b[i]) * velocity[i]
    end
    rv
end
compute_criterion(momentum, bwd, fwd) = projection(momentum, bwd) > 0 && projection(momentum, fwd) > 0
nuts_finish_tree!!(state, depth, turn) = begin
    if turn
        state = merge(state, (;current=state.first, first=state.current))
        if depth > 1
            tree = state.trees[depth]
            tree.bwd.momentum .= .-state.first.momentum
            tree.bwd.velocity .= .-state.first.velocity
            tree.summed_momentum.fwd .*= -1
        end
    end
    nuts_finish_tree!!(state, depth)
end
nuts_finish_tree!!(state, depth) = begin
    tree = state.trees[depth]
    set_log_weight!(state.trees, depth; bwd=tree.log_weight.fwd)
    suptree = state.trees[depth+1]
    # Both endpoints contain only arrays. Copy into the existing buffers.
    if depth == 1
        copy!!(suptree.bwd, state.current)
    else
        copy!!(suptree.bwd, tree.bwd)
        copy!!(tree.bwd_fwd, state.current)
        tree.summed_momentum.bwd .= tree.summed_momentum.fwd
    end
    state = nuts_tree!!(state, depth)
    state.may_continue || return merge(state, (;may_sample=false))
    weights = state.trees[depth].log_weight
    set_log_weight!(state.trees, depth+1; fwd=logaddexp(weights.fwd, weights.bwd))
    may_continue = if depth == 1
        suptree.summed_momentum.fwd .= suptree.bwd.momentum .+ state.current.momentum
        compute_criterion(suptree.summed_momentum.fwd, suptree.bwd.velocity, state.current.velocity)
    else
        suptree.summed_momentum.fwd .= tree.summed_momentum.bwd .+ tree.summed_momentum.fwd
        (
            compute_criterion(suptree.summed_momentum.fwd, suptree.bwd.velocity, state.current.velocity) &&
            compute_criterion((tree.summed_momentum.bwd, tree.bwd.momentum), suptree.bwd.velocity, tree.bwd.velocity) &&
            compute_criterion((tree.bwd_fwd.momentum, tree.summed_momentum.fwd), tree.bwd_fwd.velocity, state.current.velocity)
        )
    end
    merge(state, (;may_continue))
end
finiteorneginf(x) = isfinite(x) ? x : typeof(x)(-Inf)
min1exp(x) = x >= 0 ? one(x) : exp(x)
nuts_tree!!(state, depth) = if depth == 1
    state = merge(state, (;current=leapfrog!!(state.current, state)))
    dhamiltonian = finiteorneginf(state.init_hamiltonian - state.current.hamiltonian)
    # The zero-weight sentinel -Inf would otherwise pass a cutoff of -Inf.
    may_continue = isfinite(dhamiltonian) && dhamiltonian >= state.min_dhamiltonian
    state = merge(state, (;n_leapfrog=state.n_leapfrog + 1, may_continue,
                          divergent=!may_continue,
                          sum_metro_prob=state.sum_metro_prob + min1exp(dhamiltonian)))
    set_log_weight!(state.trees, 1; fwd=dhamiltonian)
    state.proposals[1] = copy!!(state.proposals[1], state.current)
    state
else
    state = nuts_tree!!(state, depth-1)
    state.may_continue || return merge(state, (;may_sample=false))
    swapproposal!(state, depth-1, depth)
    state = nuts_finish_tree!!(state, depth-1)
    state.may_sample || return state
    (randbernoullilog(state.rng, state.trees[depth-1].log_weight.fwd - state.trees[depth].log_weight.fwd)) && swapproposal!(state, depth-1, depth)
    state
end

end # module NUTS
