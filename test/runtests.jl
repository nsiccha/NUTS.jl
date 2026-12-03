using Test, NUTS, Random, LinearAlgebra, TOML

# A deterministic callback: these tests exercise setup and individual
# transitions, not distributional convergence or a sampling benchmark.
struct StandardNormal end
function NUTS.log_density_gradient!(::StandardNormal, q, gradient)
    gradient .= -q
    return -sum(abs2, q) / 2
end

struct QuarticTarget end
function NUTS.log_density_gradient!(::QuarticTarget, q, gradient)
    @. gradient = -q - q^3
    return -sum(abs2, q) / 2 - sum(x -> x^4, q) / 4
end

initial(; kwargs...) = (; rng=Xoshiro(42), posterior=StandardNormal(),
                        position=[0.25, -0.5], stepsize=0.1, max_depth=2,
                        kwargs...)

@testset "metric setup" begin
    for covariance in (Diagonal([0.25, 4.0]), [2.0 0.5; 0.5 1.0])
        saved = copy(covariance)
        factor = cholesky(covariance).L
        inferred = @test_logs (:warn, r"implement NUTS.msqrt") nuts!!(
            initial(; squared_scale=covariance))
        explicit = nuts!!(initial(; scale=factor, squared_scale=covariance))
        @test covariance == saved
        @test inferred.squared_scale === covariance
        @test inferred.scale * inferred.scale' ≈ covariance
        @test inferred.position == explicit.position
        @test inferred.current.log_density == explicit.current.log_density
        @test inferred.current.log_density_gradient == explicit.current.log_density_gradient
        @test inferred.n_leapfrog == explicit.n_leapfrog
        @test inferred.accept_prob == explicit.accept_prob
        @test rand(inferred.rng) == rand(explicit.rng)
    end
    covariance = [1.0 2.0; 2.0 1.0]
    saved = copy(covariance)
    @test_logs (:warn, r"implement NUTS.msqrt") @test_throws PosDefException NUTS.msqrt(covariance)
    @test covariance == saved
end

@testset "dimension-free covariance setup" begin
    for posterior in (StandardNormal(), QuarticTarget()), dimension in (1, 3, 17),
        covariance in (I, 9I, 0.25I, 2.0I, 2.0f0I)
        position = collect(1:dimension) ./ (4dimension)
        inferred = @test_logs nuts!!(initial(; posterior, position=copy(position),
                                             squared_scale=covariance))
        explicit = nuts!!(initial(; posterior, position=copy(position),
                                  scale=sqrt(covariance), squared_scale=covariance))
        @test inferred.scale isa UniformScaling
        @test inferred.scale * inferred.scale' ≈ covariance
        @test inferred.squared_scale === covariance
        @test inferred.position == explicit.position
        @test inferred.current.log_density == explicit.current.log_density
        @test inferred.current.log_density_gradient == explicit.current.log_density_gradient
        @test inferred.n_leapfrog == explicit.n_leapfrog
        @test inferred.accept_prob == explicit.accept_prob
        @test inferred.divergent == explicit.divergent
        @test rand(copy(inferred.rng)) == rand(copy(explicit.rng))
        trees, proposals = inferred.trees, inferred.proposals
        inferred, explicit = nuts!!(inferred), nuts!!(explicit)
        @test inferred.trees === trees
        @test inferred.proposals === proposals
        @test inferred.position == explicit.position
        @test inferred.current.log_density == explicit.current.log_density
        @test inferred.current.log_density_gradient == explicit.current.log_density_gradient
        @test inferred.n_leapfrog == explicit.n_leapfrog
        @test inferred.accept_prob == explicit.accept_prob
        @test inferred.divergent == explicit.divergent
        @test rand(copy(inferred.rng)) == rand(copy(explicit.rng))
    end
    for covariance in (0I, -I, -0.5I, NaN * I)
        @test_throws PosDefException NUTS.msqrt(covariance)
    end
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
        @test 1 <= state.n_leapfrog <= 2^depth - 1
        @test isfinite(state.accept_prob)
        @test 0 <= state.accept_prob <= 1
        @test state.current.log_density == -sum(abs2, state.position) / 2
        @test state.current.log_density_gradient == -state.position
        position, trees, proposals = state.position, state.trees, state.proposals
        snapshot = copy(position)
        state = nuts!!(state)
        @test state.position === position
        @test state.trees === trees
        @test state.proposals === proposals
        @test state.position !== snapshot
        @test state.current.log_density == -sum(abs2, state.position) / 2
        @test state.current.log_density_gradient == -state.position
    end
end

struct CountedNormal
    calls::Base.RefValue{Int}
    nonfinite_at::Int
end
function NUTS.log_density_gradient!(target::CountedNormal, q, gradient)
    target.calls[] += 1
    gradient .= -q
    target.calls[] >= target.nonfinite_at && return NaN
    return -sum(abs2, q) / 2
end

@testset "supplied state and lazy initialization" begin
    for supplied in (:first, :current, :trees, :proposals, :all)
        target = CountedNormal(Ref(0), typemax(Int))
        state = initial(; posterior=target, scale=I, squared_scale=I, marker=[17])
        buffers = (;first=NUTS.phase_point(2), current=NUTS.phase_point(state),
                   trees=NUTS.trees(2, 2), proposals=NUTS.proposals(2, 2))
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
        @test result.current.log_density == -sum(abs2, result.position) / 2
        @test result.current.log_density_gradient == -result.position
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
    for nonfinite_at in (2, 3, 5)
        target = CountedNormal(Ref(0), nonfinite_at)
        state = initial(; posterior=target, stepsize=0., max_depth=4,
                        scale=I, squared_scale=I, marker=[17])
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
        @test result.current.log_density == -sum(abs2, position) / 2
        @test result.current.log_density_gradient == -position
    end
end

@testset "version and changelog" begin
    version = TOML.parsefile(joinpath(@__DIR__, "..", "Project.toml"))["version"]
    changelog = read(joinpath(@__DIR__, "..", "CHANGELOG.md"), String)
    @test match(r"(?m)^## ([^\n]+)", changelog).captures[1] == version
end
