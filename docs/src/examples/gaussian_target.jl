using NUTS

struct GaussianTarget
    center::Vector{Float64}
    scale::Vector{Float64}
end

function NUTS.log_density_gradient!(target::GaussianTarget, q, gradient)
    @. gradient = (target.center - q) / target.scale
    logdensity = -sum(abs2, gradient) / 2
    gradient ./= target.scale
    return logdensity
end
