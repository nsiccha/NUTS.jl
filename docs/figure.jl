using AlgebraOfVega
import HTMXObjects

# DocumenterVitepress prefers Markdown over plain text. After the figure
# imports, that used to turn the two coordinates below into "1.252.5".
showable(MIME"text/markdown"(), [1.25, 2.5]) &&
    error("Loading the figure packages enabled Markdown display for numeric vectors")

function show_figure(spec, n_draws)
    caption = "Quantiles from $n_draws retained draws per coordinate. Blue points " *
              "compare sample and normal quantiles; the orange line marks equality. " *
              "Both axes use units of the target standard deviation."
    node = with_plot_caption(spec; plot_id="gaussian-quantiles",
                             title="Gaussian quantiles", short=caption)
    nodes = (vega_head(; source=:vendor, base="../assets/vega", runtime=:linked)..., node)
    return HTML(join(sprint(show, MIME"text/html"(), item) for item in nodes))
end
