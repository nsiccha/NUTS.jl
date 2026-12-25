using Documenter, DocumenterVitepress, NUTS
using AlgebraOfVega, DocsFits

# DocumenterVitepress prefers Markdown over plain text. Loading the figure
# packages used to turn the two coordinates below into "1.252.5" on a page.
showable(MIME"text/markdown"(), [1.25, 2.5]) &&
    error("Loading the figure packages enabled Markdown display for numeric vectors")

include("lint.jl")  # also defines `DOCS_PAGES`

makedocs(;
    modules=[NUTS],
    sitename="NUTS.jl",
    format=DocumenterVitepress.MarkdownVitepress(
        repo="github.com/nsiccha/NUTS.jl",
        devbranch="main", devurl="dev",
    ),
    pages=DOCS_PAGES,
    # Draws the figures. The site serves the Vega scripts itself.
    plugins=[DocsFits.figures_plugin(; source=:vendor)],
    checkdocs=:exports,
    warnonly=false,
    doctest=true,
)

DocumenterVitepress.deploydocs(;
    repo="github.com/nsiccha/NUTS.jl", devbranch="main", push_preview=true,
)
