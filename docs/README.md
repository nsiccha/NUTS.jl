# Documentation

The build and linter share the [page inventory](pages.jl). The Julia files in
[`src/examples/`](src/examples/) define the targets. Documenter runs them
with `include` and VitePress displays those same files as code snippets.
Keep the blank line inside each `@raw html` block before `<<<` so VitePress
reads the snippet separately from the preceding paragraph.

The old Quarto comparison is archived; `../bench/README.md` links its history.
The root README links to Start instead of maintaining another example.

Build from the repository root with Julia 1.10.13, the version used by CI:

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The committed manifest pins the documentation dependencies and already points
NUTS at the repository root. Instantiate it without re-resolving those pins.
The build executes the teaching examples and generates their figures under
`docs/build/`. It runs no benchmark or fitted-data model. Before Documenter
runs with `warnonly=false` and `checkdocs=:exports`, `lint.jl` checks the pages
with the lint that our documentation sites share. It fetches that file with
`git` from the DocsFits commit that `Project.toml` pins, so it needs the
network. Run it alone with `julia docs/lint.jl`.

DocumenterVitepress supplies the theme and base styles. Keep site-specific
colors and output wrapping in `src/.vitepress/theme/overrides.css`.
AlgebraOfVega generates Vega-Lite figures from the executed examples, and
DocsFits' `figures_plugin` in `make.jl` draws them in the browser. They follow
the page's light and dark themes. The site serves the Vega scripts itself.
The environment uses the maintained DocumenterVitepress and NodeJS releases
with Node 26 and npm 12. DocumenterVitepress now preserves backslashes in
executed HTML, so the former local escaping wrapper has been removed. The
VitePress 2 configuration retains local search, the MathJax 4 adapter and the
site's theme.
