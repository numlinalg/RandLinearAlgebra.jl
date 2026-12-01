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
import LinearAlgebra: mul!
import RandLinearAlgebra: complete_approximator, rapproximate!

export MockApproximator, MockApproximatorRecipe
export MockMul5ApproximatorRecipe
export MockCompleteApproximator
export MockRapproxApproximator, MockRapproxApproximatorRecipe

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

"""
    MockMul5ApproximatorRecipe <: ApproximatorRecipe

Working-tier `ApproximatorRecipe` that defines only the two five-argument `mul!` methods.
The library's three-argument, adjoint and binary `*` methods all reduce to these, so they can
be tested through this type. A left multiplication fills the output with `-1` and a right
multiplication fills it with `-2`.

# Fields
- `n_rows::Int64`, the number of rows of the approximation.
- `n_cols::Int64`, the number of columns of the approximation.
"""
mutable struct MockMul5ApproximatorRecipe <: ApproximatorRecipe
    n_rows::Int64
    n_cols::Int64
end

"""
    mul!(C, R::MockMul5ApproximatorRecipe, A, alpha, beta)

Left five-argument multiplication. Fills `C` with `-1`.
"""
function mul!(
    C::AbstractArray,
    R::MockMul5ApproximatorRecipe,
    A::AbstractArray,
    alpha::Number,
    beta::Number,
)
    fill!(C, -1)
end

"""
    mul!(C, A, R::MockMul5ApproximatorRecipe, alpha, beta)

Right five-argument multiplication. Fills `C` with `-2`.
"""
function mul!(
    C::AbstractArray,
    A::AbstractArray,
    R::MockMul5ApproximatorRecipe,
    alpha::Number,
    beta::Number,
)
    fill!(C, -2)
end

"""
    MockCompleteApproximator <: Approximator

Working-tier `Approximator` that defines only `complete_approximator`, which returns an
inert `MockApproximatorRecipe`. Use it to test completion dispatch, and to check that
`rapproximate` throws an `ArgumentError` from `rapproximate!` once completion succeeds.
"""
struct MockCompleteApproximator <: Approximator end

"""
    complete_approximator(approx::MockCompleteApproximator, A)

Returns `MockApproximatorRecipe(size(A, 1), size(A, 2))`.
"""
function complete_approximator(approx::MockCompleteApproximator, A::AbstractMatrix)
    return MockApproximatorRecipe(size(A, 1), size(A, 2))
end

"""
    MockRapproxApproximator <: Approximator

Working-tier `Approximator` whose `complete_approximator` returns a
`MockRapproxApproximatorRecipe` with `status` set to `false`. Use it to test `rapproximate`,
which completes the recipe and then calls `rapproximate!` on it.
"""
struct MockRapproxApproximator <: Approximator end

"""
    MockRapproxApproximatorRecipe <: ApproximatorRecipe

Working-tier `ApproximatorRecipe` that defines only `rapproximate!`. The `status` field
records whether `rapproximate!` has run.

# Fields
- `n_rows::Int64`, the number of rows of the approximation.
- `n_cols::Int64`, the number of columns of the approximation.
- `status::Bool`, `false` until `rapproximate!` runs.
"""
mutable struct MockRapproxApproximatorRecipe <: ApproximatorRecipe
    n_rows::Int64
    n_cols::Int64
    status::Bool
end

"""
    complete_approximator(approx::MockRapproxApproximator, A)

Returns `MockRapproxApproximatorRecipe(size(A, 1), size(A, 2), false)`.
"""
function complete_approximator(approx::MockRapproxApproximator, A::AbstractMatrix)
    return MockRapproxApproximatorRecipe(size(A, 1), size(A, 2), false)
end

"""
    rapproximate!(approx::MockRapproxApproximatorRecipe, A)

Sets `approx.status` to `true` and returns `nothing`.
"""
function rapproximate!(approx::MockRapproxApproximatorRecipe, A::AbstractMatrix)
    approx.status = true
    return nothing
end

end
