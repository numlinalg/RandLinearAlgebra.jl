"""
    CrossApproximation <: GeneralizedNystromCore

A form of the core matrix in a generalized Nyström decomposition. The core matrix is the
pseudoinverse of the row operator applied to the column factor,
``(S_2^\\top A S_1)^\\dagger``. When both operators are selectors this reduces to the
pseudoinverse of the intersection submatrix, ``A[I, J]^\\dagger``, for the selected row
indices ``I`` and column indices ``J``.

# Fields
- None
"""
struct CrossApproximation <: GeneralizedNystromCore end

"""
    CrossApproximationRecipe <: GeneralizedNystromCoreRecipe

A structure featuring the preallocated arrays necessary for storing the cross-approximation
core matrix of a generalized Nyström decomposition.

The core matrix is ``M^\\dagger``, the pseudoinverse of ``M = S_2^\\top A S_1``, the row
operator applied to the column factor (the intersection submatrix ``A[I, J]`` when both
operators are selectors). Rather than forming it explicitly, we store the factors of the
thin QR decomposition ``M = QR`` — the orthogonal ``Q`` and the triangular ``R`` — and apply
them (via a matrix multiply by `Q` and a triangular solve with `R`) during multiplication,
since the core equals ``R^{-1} Q'``. The factors are materialized into preallocated storage
that is reused across updates.

# Fields
- `n_rows::Int64`, the number of rows in the core matrix.
- `n_cols::Int64`, the number of columns in the core matrix.
- `Q::AbstractMatrix`, the thin orthogonal factor of the QR decomposition of the core input
    `M` (the intersection submatrix `A[I, J]` when both operators are selectors).
- `R::AbstractMatrix`, the upper triangular factor of the QR decomposition of the core input
    `M` (the intersection submatrix `A[I, J]` when both operators are selectors).
- `buffer::AbstractMatrix`, a buffer matrix used to store the intermediate result of
    applying the `Q` factor during multiplication. It has `n_rows` rows and its number of
    columns sets the block size used to process wider inputs with views and a loop.
"""
mutable struct CrossApproximationRecipe <: GeneralizedNystromCoreRecipe
    n_rows::Int64
    n_cols::Int64
    Q::AbstractMatrix
    R::AbstractMatrix
    buffer::AbstractMatrix
end

function complete_core(core::CrossApproximation, gn::GeneralizedNystrom,  A::AbstractMatrix)
    # preallocate dense storage for the thin `Q` (`(rank + oversample) x rank`) and the
    # triangular `R` (`rank x rank`) factors, which `update_core!` fills in place. Identity
    # initializers preallocate all dense entries.
    Q = Matrix{eltype(A)}(I, gn.rank + gn.oversample, gn.rank)
    R = Matrix{eltype(A)}(I, gn.rank, gn.rank)
    # preallocate a dense buffer with `rank` rows for applying the `Q` factor. Its column
    # count is the block size; inputs wider than this are processed in blocks via views.
    block_size = gn.block_size == 0 ? size(A, 2) : gn.block_size
    buffer = Matrix{eltype(A)}(undef, gn.rank, block_size)
    return CrossApproximationRecipe(
        gn.rank,
        gn.rank + gn.oversample,
        Q,
        R,
        buffer
    )
end

"""
    core_input(row::SelectorRecipe, gn::GeneralizedNystromRecipe)
    core_input(row::CompressorRecipe, gn::GeneralizedNystromRecipe)

Return the matrix ``M`` whose pseudoinverse is the cross-approximation core, ``M^\\dagger =
R^{-1} Q'``. ``M`` is the row operator applied to the already-formed column factor
`gn.Column`.

When the row operator is a [`SelectorRecipe`](@ref), ``M`` is the rows of the column factor
    at the selected row indices `gn.row_idx`, i.e. the intersection submatrix ``A[I, J]``
    (the CUR case). When it is a [`CompressorRecipe`](@ref), ``M`` is the left sketch of the
    column factor, ``S_2^\\top \\, \\mathrm{Column}`` (the generalized Nyström case).

# Arguments
- `row::Union{SelectorRecipe,CompressorRecipe}`, the completed row operator
    (`gn.row_operator`).
- `gn::GeneralizedNystromRecipe`, the recipe holding the formed column factor `gn.Column`
    and, for the selector case, the selected row indices `gn.row_idx`.

# Returns
- The matrix ``M`` to be factored by [`update_core!`](@ref).
"""
core_input(row::SelectorRecipe, gn::GeneralizedNystromRecipe) = gn.Column[gn.row_idx, :]
core_input(row::CompressorRecipe, gn::GeneralizedNystromRecipe) = row * gn.Column

function update_core!(
    core::CrossApproximationRecipe, gn::GeneralizedNystromRecipe, A::AbstractMatrix
)
    # Factor `M = Q R`. The core matrix `M^dagger = R^{-1} Q'` is never formed explicitly;
    # instead we materialize the thin `Q` and the upper triangular `R` into the preallocated
    # `core.Q` and `core.R` and apply them during multiplication. `Matrix` densifies the
    # (possibly sparse) core input so the factorization has no permutations.
    F = qr!(Matrix(core_input(gn.row_operator, gn)))
    # core.Q <- Q * [I; 0] = the thin orthogonal factor, formed in place
    copyto!(core.Q, I)
    lmul!(F.Q, core.Q)
    copyto!(core.R, F.R)
    return nothing
end


# Implement the rapproximate function for the Cross Approximation.
#
# When both operators are selectors (the CUR case) the rows are selected *dependently*: the
# row selection routine is applied to the already-selected columns `C'` rather than to the
# whole matrix. This is necessary because of the example
# 3 0 0
# 0 2 0
# 1 0 0
# where the first column would be selected. If the rows are selected disregarding the
# selection of the first column the second row would be selected, which results in an
# intersection matrix of 0 causing overflows when computing the pseudo inverse. The core is
# then formed from the entries at the intersection of the index sets.
function rapproximate!(
    approx::GeneralizedNystromRecipe{
        CrossApproximationRecipe,<:SelectorRecipe,<:SelectorRecipe
    },
    A::AbstractMatrix
)
    # select column indices
    select_indices!(
        approx.col_idx,
        approx.column_operator,
        A,
        approx.n_col_vecs,
        1
    )

    # gather the columns to select rows dependently
    copyto!(approx.Column, A[:, approx.col_idx])

    # select row indices dependent on the columns selected (from `C'`, not `A'`)
    select_indices!(
        approx.row_idx,
        approx.row_operator,
        approx.Column',
        approx.n_row_vecs,
        1
    )

    # gather the rows entries
    copyto!(approx.Row, A[approx.row_idx, :])
    # Compute the core matrix
    update_core!(approx.core, approx, A)
    return nothing
end

# For all other cases (at least one operator is a compressor) the columns and rows are
# formed *independently*: each operator is applied to `A` on its own, with no dependence
# between the column and row choices.
function rapproximate!(
    approx::GeneralizedNystromRecipe{CrossApproximationRecipe}, A::AbstractMatrix
)
    # form the columns `C` and rows `R` by applying each operator to `A` independently
    form_columns!(approx, A)
    form_rows!(approx, A)
    # Compute the core matrix
    update_core!(approx.core, approx, A)
    return nothing
end

# C <- beta * C + alpha * core * A, where the core is `M^dagger = R^{-1} Q'`
function mul!(
    C::AbstractArray,
    core::CrossApproximationRecipe,
    A::AbstractArray,
    alpha::Number,
    beta::Number
)
    # dispatch through a function barrier so the abstractly typed fields are resolved to
    # their concrete types once, keeping the blocked loop allocation-free.
    _cross_left_mul!(C, core.Q, core.R, core.buffer, A, alpha, beta)
    return nothing
end

"""
    _cross_left_mul!(C, Q, R, buffer, A, alpha, beta)

Compute `C <- beta * C + alpha * (core * A)` for the cross-approximation core, whose matrix
is `R^{-1} Q'`.

The columns of `A` are processed in blocks no wider than `buffer`, with the final partial
    block handled separately. Each block forms `R^{-1} Q' * A[:, block]` in `buffer` (a
    matrix multiply by `Q'` followed by a triangular solve with `R`) and accumulates it into
    the corresponding columns of `C`. This is the function-barrier kernel of `mul!` for a
    [`CrossApproximationRecipe`](@ref): `Q`, `R`, and `buffer` are passed as arguments so
    their concrete types are resolved once, keeping the loop allocation-free.

# Arguments
- `C::AbstractArray`, the output array, updated in place.
- `Q::AbstractMatrix`, the thin orthogonal factor of the core input `M`.
- `R::AbstractMatrix`, the upper triangular factor of the core input `M`.
- `buffer::AbstractMatrix`, scratch space with `rank` rows whose column count is the block
    size.
- `A::AbstractArray`, the right factor of the product `core * A`.
- `alpha::Number`, the scaling applied to `core * A`.
- `beta::Number`, the scaling applied to the existing `C` (when zero, `C` is overwritten).

# Returns
- `nothing`.
"""
function _cross_left_mul!(C, Q, R, buffer, A, alpha, beta)
    block_size = size(buffer, 2)
    n = size(A, 2)
    n_its = div(n, block_size)
    last_block = rem(n, block_size)
    width = min(block_size, n)
    # process the columns of `A` in blocks, handling the final partial block separately
    _cross_left_block!(C, Q, R, buffer, A, alpha, beta, 1:width)
    start = width + 1
    for i = 2:n_its
        last = start + width - 1
        _cross_left_block!(C, Q, R, buffer, A, alpha, beta, start:last)
        start = last + 1
    end
    if n_its > 0 && last_block > 0
        _cross_left_block!(C, Q, R, buffer, A, alpha, beta, start:(start + last_block - 1))
    end
    return nothing
end

"""
    _cross_left_block!(C, Q, R, buffer, A, alpha, beta, cols)

Apply one column block of the left multiply by the cross-approximation core, computing
`C[:, cols] <- beta * C[:, cols] + alpha * R^{-1} Q' * A[:, cols]`.

The block `Q' * A[:, cols]` is formed in `buffer`, the triangular solve with `R` is applied
    in place, and the result is accumulated into `C[:, cols]`. When `beta` is zero the
    destination is overwritten (and not read), matching the BLAS convention and avoiding
    propagation of uninitialized `NaN`/`Inf` values. Called once per block by
    [`_cross_left_mul!`](@ref).

# Arguments
- `C::AbstractArray`, the output array, updated in place over `cols`.
- `Q::AbstractMatrix`, the thin orthogonal factor of the core input `M`.
- `R::AbstractMatrix`, the upper triangular factor of the core input `M`.
- `buffer::AbstractMatrix`, scratch space with `rank` rows; its first `length(cols)` columns
    are used.
- `A::AbstractArray`, the right factor of the product `core * A`.
- `alpha::Number`, the scaling applied to the block result.
- `beta::Number`, the scaling applied to the existing `C[:, cols]` (when zero, it is
    overwritten).
- `cols`, the column range of this block.

# Returns
- `nothing`.
"""
function _cross_left_block!(C, Q, R, buffer, A, alpha, beta, cols)
    buf = view(buffer, :, 1:length(cols))
    mul!(buf, Q', view(A, :, cols))        # Q' * A[:, cols]
    ldiv!(UpperTriangular(R), buf)         # R^{-1} Q' A[:, cols]
    Cv = view(C, :, cols)
    # when beta is zero C is overwritten (and not read); this matches the BLAS convention
    # and avoids propagating uninitialized NaN/Inf values from C.
    if iszero(beta)
        @. Cv = alpha * buf
    else
        @. Cv = beta * Cv + alpha * buf
    end
    return nothing
end

# C <- beta * C + alpha * A * core, where the core is `M^dagger = R^{-1} Q'`
function mul!(
    C::AbstractArray,
    A::AbstractArray,
    core::CrossApproximationRecipe,
    alpha::Number,
    beta::Number
)
    # dispatch through a function barrier so the abstractly typed fields are resolved to
    # their concrete types once, keeping the blocked loop allocation-free.
    _cross_right_mul!(C, core.Q, core.R, core.buffer, A, alpha, beta)
    return nothing
end

"""
    _cross_right_mul!(C, Q, R, buffer, A, alpha, beta)

Compute `C <- beta * C + alpha * (A * core)` for the cross-approximation core, whose matrix
is `R^{-1} Q'`.

The rows of `A` are processed in blocks no taller than `buffer`, with the final partial
    block handled separately. Each block forms `A[block, :] * R^{-1} Q'` (a triangular solve
    with `R` in the transposed `buffer`, followed by a matrix multiply by `Q'`) and
    accumulates it into the corresponding rows of `C`. This is the function-barrier kernel
    of `mul!` for a [`CrossApproximationRecipe`](@ref): `Q`, `R`, and `buffer` are passed as
    arguments so their concrete types are resolved once, keeping the loop allocation-free.

# Arguments
- `C::AbstractArray`, the output array, updated in place.
- `Q::AbstractMatrix`, the thin orthogonal factor of the core input `M`.
- `R::AbstractMatrix`, the upper triangular factor of the core input `M`.
- `buffer::AbstractMatrix`, scratch space with `rank` rows whose column count is the block
    size.
- `A::AbstractArray`, the left factor of the product `A * core`.
- `alpha::Number`, the scaling applied to `A * core`.
- `beta::Number`, the scaling applied to the existing `C` (when zero, `C` is overwritten).

# Returns
- `nothing`.
"""
function _cross_right_mul!(C, Q, R, buffer, A, alpha, beta)
    block_size = size(buffer, 2)
    n = size(A, 1)
    n_its = div(n, block_size)
    last_block = rem(n, block_size)
    width = min(block_size, n)
    # process the rows of `A` in blocks, handling the final partial block separately
    _cross_right_block!(C, Q, R, buffer, A, alpha, beta, 1:width)
    start = width + 1
    for i = 2:n_its
        last = start + width - 1
        _cross_right_block!(C, Q, R, buffer, A, alpha, beta, start:last)
        start = last + 1
    end
    if n_its > 0 && last_block > 0
        _cross_right_block!(C, Q, R, buffer, A, alpha, beta, start:(start + last_block - 1))
    end
    return nothing
end

"""
    _cross_right_block!(C, Q, R, buffer, A, alpha, beta, rows)

Apply one row block of the right multiply by the cross-approximation core, computing
`C[rows, :] <- beta * C[rows, :] + alpha * A[rows, :] * R^{-1} Q'`.

The block `A[rows, :]` is copied into `buffer` (used transposed, so the block has
    `length(rows)` rows and `rank` columns), the triangular solve with `R` is applied in
    place, and the result is multiplied by `Q'` into `C[rows, :]` (a `mul!` that honors
    `alpha`/`beta`, overwriting the destination when `beta` is zero). Called once per block
    by [`_cross_right_mul!`](@ref).

# Arguments
- `C::AbstractArray`, the output array, updated in place over `rows`.
- `Q::AbstractMatrix`, the thin orthogonal factor of the core input `M`.
- `R::AbstractMatrix`, the upper triangular factor of the core input `M`.
- `buffer::AbstractMatrix`, scratch space with `rank` rows; its first `length(rows)` columns
    are used (transposed).
- `A::AbstractArray`, the left factor of the product `A * core`.
- `alpha::Number`, the scaling applied to the block result.
- `beta::Number`, the scaling applied to the existing `C[rows, :]` (when zero, it is
    overwritten).
- `rows`, the row range of this block.

# Returns
- `nothing`.
"""
function _cross_right_block!(C, Q, R, buffer, A, alpha, beta, rows)
    # buf = A[rows, :] * R^{-1} with a triangular solve, then multiply by Q'. The buffer is
    # used transposed so each block has `width` rows and `rank` columns.
    buf = transpose(view(buffer, :, 1:length(rows)))
    copyto!(buf, view(A, rows, :))
    rdiv!(buf, UpperTriangular(R))
    Cv = view(C, rows, :)
    mul!(Cv, buf, Q', alpha, beta)
    return nothing
end
