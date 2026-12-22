using Test, NUTS, Random, LinearAlgebra, TOML

# A deterministic callback: these tests exercise setup and individual
# transitions, not distributional convergence or a sampling benchmark.
include(joinpath(@__DIR__, "..", "docs", "src", "examples", "standard_normal.jl"))
include("reference.jl")

struct QuarticTarget end
function NUTS.log_density_gradient!(::QuarticTarget, q, gradient)
    @. gradient = -q - q^3
    return -sum(abs2, q) / 2 - sum(x -> x^4, q) / 4
end

initial(; kwargs...) = (; rng=Xoshiro(42), posterior=StandardNormal(),
                        position=[0.25, -0.5], stepsize=0.1, max_depth=2,
                        kwargs...)

function check_transition(actual, expected)
    @test actual.position == expected.position
    @test actual.current.log_density == expected.current.log_density
    @test actual.current.log_density_gradient == expected.current.log_density_gradient
    @test actual.n_leapfrog == expected.n_leapfrog
    @test actual.accept_prob == expected.accept_prob
    @test actual.divergent == expected.divergent
    @test actual.rng == expected.rng
end

# Construct the two inputs and run the first transition in the same function.
function check_metric(input, scale, squared_scale)
    control = merge(input, (; rng=copy(input.rng), position=copy(input.position),
                            scale, squared_scale))
    inferred = nuts!!(input)
    explicit = nuts!!(control)
    @test inferred.scale * inferred.scale' ≈ squared_scale
    @test inferred.squared_scale === squared_scale
    check_transition(inferred, explicit)

    reused = nuts!!(inferred)
    @test reused.trees === inferred.trees
    @test reused.proposals === inferred.proposals
    check_transition(reused, nuts!!(explicit))
    return reused
end

@testset "metric setup" begin
    @test_logs check_metric(initial(), I, I)
    @test_logs check_metric(initial(; scale=2I), 2I, 4I)
    for covariance in (Diagonal([0.25, 4.0]), [2.0 0.5; 0.5 1.0])
        saved = copy(covariance)
        @test_logs check_metric(initial(; squared_scale=covariance), cholesky(covariance).L, covariance)
        @test covariance == saved
    end
    covariance = [1.0 2.0; 2.0 1.0]
    saved = copy(covariance)
    @test_throws PosDefException nuts!!(initial(; squared_scale=covariance))
    @test covariance == saved
end

@testset "dimension-free covariance setup" begin
    for posterior in (StandardNormal(), QuarticTarget()), dimension in (1, 3, 17),
        covariance in (I, 9I, 0.25I, 2.0I, 2.0f0I)
        position = collect(1:dimension) ./ (4dimension)
        state = initial(; posterior, position, squared_scale=covariance)
        result = @test_logs check_metric(state, sqrt(covariance), covariance)
        @test result.scale isa UniformScaling
    end
    for covariance in (0I, -I, -0.5I, NaN * I)
        @test_throws PosDefException nuts!!(initial(; squared_scale=covariance))
    end
end

struct CorrelatedNormal
    precision::Matrix{Float64}
end
function NUTS.log_density_gradient!(target::CorrelatedNormal, q, gradient)
    mul!(gradient, target.precision, q, -1, 0)
    return dot(q, gradient) / 2
end

function check_reference(posterior, covariance, stepsize, seed; max_depth=6, transitions=4)
    rng = Xoshiro(seed)
    position = randn(Xoshiro(seed + 1), size(covariance, 1)) ./ 2
    state = (; rng=copy(rng), posterior, position, stepsize, max_depth, squared_scale=covariance)
    return map(1:transitions) do _
        expected = Reference.transition(rng, posterior, copy(state.position), stepsize, covariance, max_depth)
        state = nuts!!(state)
        agrees = state.position ≈ expected.position && state.n_leapfrog == expected.n &&
                 state.accept_prob ≈ expected.accept_prob && state.rng == rng &&
                 state.divergent == (expected.ending == :divergent)
        (; agrees, expected.ending)
    end
end

@testset "agreement with a stored-trajectory reference" begin
    results = mapreduce(vcat, Iterators.product((1, 2, 5), (0.03, 0.2, 0.7, 1.9, 6.0), 1:12)) do (dimension, stepsize, seed)
        factor = randn(Xoshiro(seed), dimension, dimension)
        covariance = factor * factor' / dimension + I
        mapreduce(vcat, (QuarticTarget(), CorrelatedNormal(inv(cholesky(covariance))),
                         CorrelatedNormal(covariance))) do posterior
            check_reference(posterior, covariance, stepsize, seed)
        end
    end
    @test all(result.agrees for result in results)
    # Every way of ending a trajectory must occur, or the comparison says little.
    @test Set(result.ending for result in results) == Set((:turn, :subtree_turn, :divergent, :max_depth))
end

function check_normal_draw(state)
    @test state.current.log_density == -sum(abs2, state.position) / 2
    @test state.current.log_density_gradient == -state.position
end

function reused_allocations(input)
    state = nuts!!(input)
    state = nuts!!(state)
    return @allocated nuts!!(state)
end

@testset "depth and reusable state" begin
    for depth in (0, -1, 1.5)
        state = initial(; max_depth=depth, posterior=nothing)
        rng = copy(state.rng)
        position = copy(state.position)
        @test_throws ArgumentError nuts!!(state)
        @test state.position == position
        @test rand(state.rng) == rand(rng)
    end
    for depth in (1, 2, 4)
        state = nuts!!(initial(; max_depth=depth, scale=I, squared_scale=I))
        @test length(state.proposals) == depth + 1
        @test 1 <= state.n_leapfrog <= 2^depth - 1
        @test isfinite(state.accept_prob)
        @test 0 <= state.accept_prob <= 1
        check_normal_draw(state)
        position, trees, proposals = state.position, state.trees, state.proposals
        snapshot = copy(position)
        state = nuts!!(state)
        @test state.position === position
        @test state.trees === trees
        @test state.proposals === proposals
        @test state.position !== snapshot
        check_normal_draw(state)
    end
    # A zero step size exercises every tree depth without an early U-turn.
    for metric in ((;), (; squared_scale=I), (; scale=I, squared_scale=I),
                   (; scale=Diagonal([0.5, 2.0]), squared_scale=Diagonal([0.25, 4.0])),
                   (; scale=LowerTriangular([1.0 0.0; 0.5 1.0]), squared_scale=[1.0 0.5; 0.5 1.25]))
        @test reused_allocations(initial(; stepsize=0., max_depth=4, metric...)) == 0
    end
end

struct CountedNormal
    calls::Base.RefValue{Int}
    nonfinite_at::Int
    failure::Float64
end
function NUTS.log_density_gradient!(target::CountedNormal, q, gradient)
    target.calls[] += 1
    density = NUTS.log_density_gradient!(StandardNormal(), q, gradient)
    return target.calls[] >= target.nonfinite_at ? target.failure : density
end

struct FailingTarget end
function NUTS.log_density_gradient!(::FailingTarget, q, gradient)
    gradient .= NaN
    error("target failure")
end

factor(covariance) = cholesky(covariance).L
factor(covariance::UniformScaling) = sqrt(covariance)

struct ShiftedNormal
    center::Float64
end
function NUTS.log_density_gradient!(target::ShiftedNormal, q, gradient)
    gradient .= target.center .- q
    return -sum(abs2, gradient) / 2
end

@testset "position precision" begin
    for position in (Float32[1e9], [1], 1.0:2.0, zeros(1, 1))
        target = CountedNormal(Ref(0), typemax(Int), NaN)
        state = initial(; posterior=target, position)
        rng = copy(state.rng)
        @test_throws ArgumentError nuts!!(state)
        @test target.calls[] == 0
        @test state.rng == rng
    end

    # At 1e9 a Float32 buffer would round all four distinct draws to the center.
    center = 1e9
    storage = [center, -1.0]
    position = view(storage, 1:1)
    state = initial(; posterior=ShiftedNormal(center), position,
                    stepsize=0.5, max_depth=4, scale=I, squared_scale=I)
    draws = Float64[]
    for _ in 1:4
        state = nuts!!(state)
        @test state.position === position
        @test state.position == state.current.position
        @test state.current.log_density == -(position[1] - center)^2 / 2
        @test state.current.log_density_gradient == [center - position[1]]
        push!(draws, position[1])
    end
    @test allunique(draws)
    @test all(==(Float32(center)), Float32.(draws))
    @test storage[2] == -1.0
end

@testset "editing a returned position requires a fresh state" begin
    target = CountedNormal(Ref(0), typemax(Int), NaN)
    config = (; posterior=target, stepsize=0.5, max_depth=6, scale=I, squared_scale=I)
    state = nuts!!(initial(; config..., position=zeros(2)))
    control = deepcopy(state)
    target.calls[] = 0
    @test_throws ArgumentError nuts!!(merge(state, (; position=Float32.(state.position))))
    state.position .= 10.0
    @test_throws ArgumentError nuts!!(state)
    @test target.calls[] == 0
    @test state.rng == control.rng
    @test state.position == [10.0, 10.0]
    @test state.current == control.current

    fresh = nuts!!((; config..., rng=copy(state.rng), position=copy(state.position)))
    @test target.calls[] == fresh.n_leapfrog + 1
    check_normal_draw(fresh)

    # Restoring the previous value must leave the original trajectory intact.
    state.position .= control.position
    target.calls[] = 0
    resumed = nuts!!(state)
    expected = nuts!!(control)
    @test target.calls[] == resumed.n_leapfrog
    check_transition(resumed, expected)
    @test resumed.position != fresh.position
end

# A reused state with replaced inputs must continue like a fresh state that
# starts from the same draw and generator with the complete configuration.
function check_replacement(state, replacement, scale, squared_scale)
    replaced = merge(state, replacement)
    fresh = nuts!!((; rng=copy(state.rng), replaced.posterior, position=copy(state.position),
                    state.stepsize, state.max_depth, scale, squared_scale))
    result = nuts!!(replaced)
    check_transition(result, fresh)
    @test result.scale == scale
    @test result.squared_scale == squared_scale
    # The replacement also holds for later transitions.
    next = nuts!!(result)
    @test next.scale === result.scale
    @test next.squared_scale === result.squared_scale
    check_transition(next, nuts!!(fresh))
    return next
end

@testset "replacing the metric or target of a reused state" begin
    reused(; kwargs...) = nuts!!(initial(; stepsize=0.4, max_depth=5, kwargs...))
    lower = LowerTriangular([1.5 0.0; -0.4 0.7])
    dense = lower * lower'
    # Neighbours cover a new value of the same type and a change of type.
    metrics = (4.0I, 9.0I, Diagonal([0.25, 4.0]), Diagonal([1.0, 0.09]), [2.0 0.5; 0.5 1.0], dense)
    for (old, new) in zip(metrics, (metrics[2:end]..., metrics[1]))
        old_scale, scale = factor.((old, new))
        check_replacement(reused(; squared_scale=old), (; squared_scale=new), scale, new)
        check_replacement(reused(; scale=old_scale), (; scale), scale, scale * scale')
    end

    # A covariance has many factors, so a supplied pair stays as it is.
    upper = UpperTriangular([0.7 -0.4; 0.0 1.5])
    result = check_replacement(reused(), (; scale=upper, squared_scale=upper * upper'), upper, upper * upper')
    @test result.scale === upper
    # The factor derived from a new covariance has another type than this one.
    check_replacement(result, (; squared_scale=dense), factor(dense), dense)
    # A new wrapper around the same array is not a replacement.
    entries = [0.25, 4.0]
    state = reused(; squared_scale=Diagonal(entries))
    @test nuts!!(merge(state, (; squared_scale=Diagonal(entries)))).scale === state.scale

    # A new target costs one evaluation at the current draw, and only once.
    posterior = ShiftedNormal(3.0)
    check_replacement(reused(; posterior=ShiftedNormal(0.0)), (; posterior), I, I)
    check_replacement(reused(), (; posterior, squared_scale=dense), factor(dense), dense)
    target = CountedNormal(Ref(0), typemax(Int), NaN)
    state = merge(reused(), (; posterior=target))
    state = nuts!!(state)
    @test target.calls[] == state.n_leapfrog + 1
    target.calls[] = 0
    state = nuts!!(state)
    @test target.calls[] == state.n_leapfrog
end

@testset "a failed replacement leaves the previous state usable" begin
    state = nuts!!(initial())
    control = deepcopy(state)
    for (replacement, failure) in ((; squared_scale=[1.0 2.0; 2.0 1.0]) => PosDefException,
                                   (; squared_scale=-I) => PosDefException,
                                   (; posterior=FailingTarget()) => ErrorException)
        @test_throws failure nuts!!(merge(state, replacement))
        @test state.rng == control.rng
        @test state.current == control.current
    end
    check_transition(nuts!!(state), nuts!!(control))
end

@testset "supplied state and lazy initialization" begin
    for supplied in (:first, :current, :trees, :proposals, :all)
        target = CountedNormal(Ref(0), typemax(Int), NaN)
        state = initial(; posterior=target, scale=I, squared_scale=I, marker=[17])
        dimension = length(state.position)
        buffers = (;first=NUTS.phase_point(dimension), current=NUTS.phase_point(state),
                   trees=NUTS.trees(dimension, state.max_depth),
                   proposals=NUTS.proposals(dimension, state.max_depth))
        state = merge(state, supplied == :all ? buffers : NamedTuple{(supplied,)}((buffers[supplied],)))
        target.calls[] = 0
        result = nuts!!(state)
        @test target.calls[] == result.n_leapfrog + (supplied in (:current, :all) ? 0 : 1)
        @test result.marker === state.marker
        @test result.position === state.position
        for field in (:trees, :proposals)
            if hasproperty(state, field)
                @test result[field] === state[field]
            end
        end
        # A direction change can swap the two phase points, but must keep
        # caller-supplied storage in the returned state.
        for field in (:first, :current)
            if hasproperty(state, field)
                @test state[field].position === result.first.position ||
                      state[field].position === result.current.position
            end
        end
        check_normal_draw(result)
        target.calls[] = 0
        reused = nuts!!(result)
        @test target.calls[] == reused.n_leapfrog
        @test keys(reused) == keys(result)
        @test typeof(reused) == typeof(result)
        @test reused.marker === state.marker
    end
end

@testset "divergence returns the complete state" begin
    # Zero step size keeps the finite steps on the initial phase point and
    # makes the requested callback count determine the divergence depth.
    for nonfinite_at in (2, 3, 4, 5, 7), failure in (NaN, -Inf, Inf), cutoff in (-1000.0, -Inf)
        target = CountedNormal(Ref(0), nonfinite_at, failure)
        state = initial(; posterior=target, stepsize=0., max_depth=4,
                        min_dhamiltonian=cutoff, scale=I, squared_scale=I, marker=[17])
        position = copy(state.position)
        result = nuts!!(state)
        @test result isa NamedTuple
        @test result.divergent
        @test !result.may_continue
        @test !result.may_sample
        @test result.n_leapfrog == nonfinite_at - 1
        @test target.calls[] == nonfinite_at
        @test result.accept_prob == (nonfinite_at - 2) / (nonfinite_at - 1)
        @test result.position == position
        @test result.marker === state.marker
        check_normal_draw(result)
    end
end

@testset "disabling the cutoff still permits large finite energy errors" begin
    config = (; stepsize=100.0, max_depth=1, scale=I, squared_scale=I)
    limited = nuts!!(initial(; config..., position=zeros(1)))
    unlimited = nuts!!(initial(; config..., position=zeros(1), min_dhamiltonian=-Inf))
    @test limited.divergent
    @test !unlimited.divergent
    @test limited.n_leapfrog == unlimited.n_leapfrog == 1
    @test isfinite(unlimited.trees[1].log_weight.fwd)
    @test unlimited.trees[1].log_weight.fwd < limited.min_dhamiltonian
end

@testset "version and changelog" begin
    version = TOML.parsefile(joinpath(@__DIR__, "..", "Project.toml"))["version"]
    changelog = read(joinpath(@__DIR__, "..", "CHANGELOG.md"), String)
    @test match(r"(?m)^## ([^\n]+)", changelog).captures[1] == version
end
