# A plain NUTS transition for checking the in-place sampler. It stores every
# phase point in time order, sums momenta from scratch and draws random numbers
# in the sampler's order, so both must agree transition by transition.
module Reference

using NUTS, Random, LinearAlgebra

struct Point
    position::Vector{Float64}
    momentum::Vector{Float64}
    gradient::Vector{Float64}
    hamiltonian::Float64
end

mutable struct Steps
    n::Int
    probability::Float64
    divergent::Bool
end

function density(posterior, position)
    gradient = similar(position)
    return NUTS.log_density_gradient!(posterior, position, gradient), gradient
end
energy(log_density, momentum, covariance) = -log_density + dot(momentum, covariance * momentum) / 2
bernoulli(rng, logprob) = logprob > 0 || -randexp(rng) < logprob
logsum(a, b) = max(a, b) + log1p(exp(-abs(a - b)))

function leapfrog(point, step, posterior, covariance)
    half = point.momentum + step / 2 * point.gradient
    position = point.position + step * (covariance * half)
    log_density, gradient = density(posterior, position)
    momentum = half + step / 2 * gradient
    return Point(position, momentum, gradient, energy(log_density, momentum, covariance))
end

# The first and last points must both move along the summed momentum.
function straight(points, covariance)
    total = sum(point.momentum for point in points)
    return all(dot(total, covariance * points[i].momentum) > 0 for i in (1, lastindex(points)))
end
# Joining two trees also checks each one extended by the other's nearest point.
joins(a, b, covariance) = straight([a; b], covariance) &&
    straight([a; b[1:1]], covariance) && straight([a[end:end]; b], covariance)

# Returns the new points in integration order, their log weight, the selected
# point and whether the trajectory may continue.
function subtree(rng, start, depth, step, config, steps)
    if depth == 1
        point = leapfrog(start, step, config.posterior, config.covariance)
        change = config.hamiltonian - point.hamiltonian
        valid = isfinite(change) && change >= -1000
        steps.n += 1
        steps.probability += isfinite(change) ? min(1, exp(change)) : 0
        steps.divergent = !valid
        return [point], change, point, valid
    end
    a, weight_a, draw_a, valid = subtree(rng, start, depth - 1, step, config, steps)
    valid || return a, weight_a, draw_a, false
    b, weight_b, draw_b, valid = subtree(rng, a[end], depth - 1, step, config, steps)
    valid || return a, weight_a, draw_a, false
    weight = logsum(weight_a, weight_b)
    draw = bernoulli(rng, weight_b - weight) ? draw_b : draw_a
    return [a; b], weight, draw, joins(a, b, config.covariance)
end

function transition(rng, posterior, position, stepsize, covariance, max_depth)
    log_density, gradient = density(posterior, position)
    momentum = cholesky(covariance).L' \ randn(rng, length(position))
    initial = Point(position, momentum, gradient, energy(log_density, momentum, covariance))
    config = (; posterior, covariance, initial.hamiltonian)
    steps = Steps(0, 0.0, false)
    result(draw, ending) = (; draw.position, steps.n, accept_prob=steps.probability / steps.n, ending)
    points, weight, draw, forward = [initial], 0.0, initial, true
    for depth in 1:max_depth
        # `points` stays in integration order, so a new direction reverses it.
        if rand(rng, Bool)
            forward = !forward
            reverse!(points)
        end
        step = forward ? stepsize : -stepsize
        new, new_weight, new_draw, valid = subtree(rng, points[end], depth, step, config, steps)
        valid || return result(draw, steps.divergent ? :divergent : :subtree_turn)
        bernoulli(rng, new_weight - weight) && (draw = new_draw)
        proceed = joins(points, new, covariance)
        append!(points, new)
        weight = logsum(weight, new_weight)
        proceed || return result(draw, :turn)
    end
    return result(draw, :max_depth)
end

end
