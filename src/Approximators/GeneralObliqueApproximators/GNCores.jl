"""
    GeneralizedNystromCore

An abstract type for computing the core linking matrix in a generalized Nyström
decomposition.
"""
abstract type GeneralizedNystromCore end

"""
    GeneralizedNystromCoreRecipe

An abstract type for the recipes containing the preallocated information required for
    computing the core linking matrix in a generalized Nyström decomposition.
"""
abstract type GeneralizedNystromCoreRecipe end

"""
    GeneralizedNystromCoreAdjoint{S} <: GeneralizedNystromCoreRecipe

A structure for the adjoint of an `GeneralizedNystromCoreRecipe`.

# Fields

  - `Parent::GeneralizedNystromCoreRecipe`, the approximator that we are taking the adjoint.
"""
struct GeneralizedNystromCoreAdjoint{S<:GeneralizedNystromCoreRecipe} <:
       GeneralizedNystromCoreRecipe
    parent::S
end

adjoint(A::GeneralizedNystromCoreRecipe) = GeneralizedNystromCoreAdjoint(A)
# Undo the transpose
adjoint(A::GeneralizedNystromCoreAdjoint{<:GeneralizedNystromCoreRecipe}) = A.parent
# Make transpose wrapper function
transpose(A::GeneralizedNystromCoreRecipe) = GeneralizedNystromCoreAdjoint(A)
# Undo the transpose wrapper
transpose(A::GeneralizedNystromCoreAdjoint{<:GeneralizedNystromCoreRecipe}) = A.parent

###################################
# Size of GeneralizedNystromCore 
###################################
function Base.size(S::GeneralizedNystromCoreRecipe)
    return S.n_rows, S.n_cols
end

function Base.size(S::GeneralizedNystromCoreRecipe, dim::Int64)
    ((dim < 1) || (dim > 2)) && throw(DomainError("`dim` must be 1 or 2."))
    return dim == 1 ? S.n_rows : S.n_cols
end

function Base.size(S::GeneralizedNystromCoreAdjoint)
    return S.parent.n_cols, S.parent.n_rows
end

function Base.size(S::GeneralizedNystromCoreAdjoint, dim::Int64)
    ((dim < 1) || (dim > 2)) && throw(DomainError("`dim` must be 1 or 2."))
    return dim == 1 ? S.parent.n_cols : S.parent.n_rows
end

# add the mul! functions for GeneralizedNystromCore matrices
function mul!(
    C::AbstractArray, 
    core::GeneralizedNystromCoreRecipe, 
    A::AbstractArray, 
    alpha::Number, 
    beta::Number
)
    return throw(
        ArgumentError(
            "No method `mul!` defined for ($(typeof(C)), $(typeof(core)), \
            $(typeof(A)), $(typeof(alpha)), $(typeof(beta)))."
        )
    )
end

function mul!(
    C::AbstractArray, 
    A::AbstractArray, 
    core::GeneralizedNystromCoreRecipe, 
    alpha::Number, 
    beta::Number
)
    return throw(
        ArgumentError(
            "No method `mul!` defined for ($(typeof(C)), $(typeof(A)), \
            $(typeof(core)), $(typeof(alpha)), $(typeof(beta)))."
        )
    )
end

# C <- beta * C + alpha * core' * A
function mul!(  
    C::AbstractArray,
    core::GeneralizedNystromCoreAdjoint,
    A::AbstractArray,
    alpha::Number,
    beta::Number
)
    mul!(transpose(C), transpose(A), core.parent, alpha, beta)
    return nothing
end

# C <- beta * C + alpha * A * core'
function mul!(
    C::AbstractArray, 
    A::AbstractArray, 
    core::GeneralizedNystromCoreAdjoint, 
    alpha::Number, 
    beta::Number
)
    mul!(transpose(C), core.parent, transpose(A), alpha, beta)
    return nothing
end

# C <- core * A
function mul!(C::AbstractArray, core::GeneralizedNystromCoreRecipe, A::AbstractArray)
    mul!(C, core, A, 1.0, 0.0)
    return nothing
end

# C <- A * core
function mul!(C::AbstractArray, A::AbstractArray, core::GeneralizedNystromCoreRecipe)
    mul!(C, A, core, 1.0, 0.0)
    return nothing
end

# C <- core' * A
function mul!(C::AbstractArray, core::GeneralizedNystromCoreAdjoint, A::AbstractArray)
    mul!(transpose(C), transpose(A), core.parent)
    return nothing
end

# C <- A * core'
function mul!(C::AbstractArray, A::AbstractArray, core::GeneralizedNystromCoreAdjoint)
    mul!(transpose(C), core.parent, transpose(A))
    return nothing
end

# core * A
function (*)(core::GeneralizedNystromCoreRecipe, A::AbstractArray)
    core_rows = size(core, 1)
    a_cols = size(A, 2)
    C = a_cols == 1 ? zeros(eltype(A), core_rows) : zeros(eltype(A), core_rows, a_cols)
    mul!(C, core, A)
    return C
end

# A * core
function (*)(A::AbstractArray, core::GeneralizedNystromCoreRecipe)
    core_cols = size(core, 2)
    a_rows = size(A, 1)
    C = a_rows == 1 ? zeros(eltype(A), core_cols)' : zeros(eltype(A), a_rows, core_cols)
    mul!(C, A, core)
    return C
end

# core' * A
function (*)(core::GeneralizedNystromCoreAdjoint, A::AbstractArray)
    core_rows = size(core, 1)
    a_cols = size(A, 2)
    C = a_cols == 1 ? zeros(eltype(A), core_rows) : zeros(eltype(A), core_rows, a_cols)
    mul!(C, core, A)
    return C
end

# A * core'
function (*)(A::AbstractArray, core::GeneralizedNystromCoreAdjoint)
    core_cols = size(core, 2)
    a_rows = size(A, 1)
    C = a_rows == 1 ? zeros(eltype(A), core_cols)' : zeros(eltype(A), a_rows, core_cols)
    mul!(C, A, core)
    return C
end
