# Archived Gaussian timing comparison

The former timing experiment is preserved in
[revision 201e842](https://github.com/nsiccha/NUTS.jl/tree/201e84258db81945f8e3727f824dcddb5b1d391c/bench).
Its source and environment are historical evidence, not a supported runnable
benchmark. The executable entry point and dependency environment were retired:
they require CmdStan and AdvancedHMC, which are outside the maintained stack.

Its timing boundaries differ between methods and some initialization uses
global randomness. No current performance conclusion relies on those results.
The maintained manual contains a separate synthetic teaching example; focused
setup and transition checks live in `test/runtests.jl`. Neither replaces a
reviewed performance study.
