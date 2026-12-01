"""
    MockApproximators

Shared mock `Approximator` and `ApproximatorRecipe` types for the approximator tests.

The types are grouped by behavior. The **inert** tier holds fields only and
defines no methods, so the abstract fallbacks in `RandLinearAlgebra` throw
`ArgumentError`. Working tiers define just enough interface to test one piece of 
functionality.

!!! note
    This file is included from `preamble.jl`, which is included within the module of each
    test file, so each test module gets its own copy of `MockApproximators`. Methods
    defined on a mock in one test file therefore never leak into another test file.
"""
module MockApproximators
using RandLinearAlgebra

export MockApproximator, MockApproximatorRecipe

"""
    MockApproximator <: Approximator

Inert `Approximator` with no fields and no methods. Calling `complete_approximator` on it
reaches the abstract fallback and throws an `ArgumentError`.
"""
struct MockApproximator <: Approximator end

"""
    MockApproximatorRecipe <: ApproximatorRecipe

Inert `ApproximatorRecipe` that holds only its dimensions and defines no methods. Use it to
test functionality that depends only on `n_rows` and `n_cols` (`size`, `adjoint`, dimension
checks), and to check that `rapproximate!`, `mul!` and approximator-error fallbacks throw an
`ArgumentError`.

# Fields
- `n_rows::Int64`, the number of rows of the approximation.
- `n_cols::Int64`, the number of columns of the approximation.
"""
mutable struct MockApproximatorRecipe <: ApproximatorRecipe
    n_rows::Int64
    n_cols::Int64
end

end
