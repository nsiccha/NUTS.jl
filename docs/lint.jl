# The lint that all our documentation sites share, from one fixed commit of
# DocsFits. It needs no installed package: `julia docs/lint.jl`.
# Through git, because raw.githubusercontent.com refuses some GitHub runners (503).
include("pages.jl")
let dir = mktempdir()
    run(`git clone -q --no-checkout https://github.com/nsiccha/DocsFits.jl $dir`)
    run(`git -C $dir checkout -q --detach 764cc2b6f0de4674fa518ec750e400be3248d474`)
    include(joinpath(dir, "src", "Lint.jl"))
end
Lint.lint_docs(@__DIR__, DOCS_PAGES; figure="show_figure(")
