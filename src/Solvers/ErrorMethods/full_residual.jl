"""
    FullResidual <: SolverError

A `SolverError` structure for computing the norm of the full residual, ``b-Ax``.

# Fields
- None
"""
struct FullResidual <: SolverError end

"""
    FullResidual <: SolverErrorRecipe

A `SolverErrorResidual` structure for computing the norm of the full residual, ``b-Ax``

# Fields
- `residual::AbstractVector`, a container for the residual ``b-Ax``.
"""
mutable struct FullResidualRecipe{V<:AbstractVector} <: SolverErrorRecipe
    residual::V
end

function complete_error(
    error::FullResidual,
    solver::Solver, 
    A::AbstractMatrix, 
    b::AbstractVector
)
    return FullResidualRecipe{typeof(b)}(zeros(size(b,1)))
end

function compute_error(
        error::FullResidualRecipe,
        solver::SolverRecipe,
        x::AbstractVector,
        A::AbstractMatrix,
        b::AbstractVector
    )::Float64
    copyto!(error.residual, b)
    mul!(error.residual, A, x, -1.0, 1.0)
    return norm(error.residual)
end

function compute_error(
        error::FullResidualRecipe,
        solver::SolverRecipe,
        A::AbstractMatrix,
        b::AbstractVector
    )::Float64
    return compute_error(error, solver, solver.solution_vec, A, b)
end
