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

@testset "version and changelog" begin
    version = TOML.parsefile(joinpath(@__DIR__, "..", "Project.toml"))["version"]
    changelog = read(joinpath(@__DIR__, "..", "CHANGELOG.md"), String)
    @test match(r"(?m)^## ([^\n]+)", changelog).captures[1] == version
end
