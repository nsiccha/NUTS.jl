using NUTS

struct StandardNormal end
function NUTS.log_density_gradient!(::StandardNormal, q, gradient)
    @. gradient = -q
    return -sum(abs2, q) / 2
end
