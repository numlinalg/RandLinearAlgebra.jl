module fjlt 
include("../test_helpers/preamble.jl")
import Hadamard: hadamard

Random.seed!(2131)
@testset "FJLT" begin
    @testset "FJLT: Compressor" begin
        # Verify Supertype
        @test supertype(FJLT) == Compressor

        # Verify fields and types
        @test fieldnames(FJLT) == (
            :cardinality, 
            :compression_dim, 
            :block_size, 
            :sparsity, 
            :type
        )
        @test fieldtypes(FJLT) == (Cardinality, Int64, Int64, Float64, Type{<:Number})

        fixed = FixedPatternFJLT(
            cardinality=Right(),
            compression_dim=3,
            block_size=4,
            sparsity=0.2,
            type=Float32,
        )
        @test fixed.cardinality == Right()
        @test fixed.compression_dim == 3
        @test fixed.block_size == 4
        @test fixed.sparsity == 0.2
        @test fixed.type == Float32

        # Verify the Internal Constructor, which FJLT and FixedPatternFJLT share
        for Technique in (FJLT, FixedPatternFJLT)
            let cardinality = Left(), comp_dim = 0, bs = 2, sparsity = 0.0, type = Float64
                @test_throws ArgumentError(
                    "Field `compression_dim` must be positive."
                ) Technique(
                    cardinality, comp_dim, bs, sparsity, type
                )
            end

            let cardinality = Left(), comp_dim = 1, bs = 0, sparsity = 0.0, type = Float64
                @test_throws ArgumentError(
                    "Field `block_size` must be positive."
                ) Technique(
                    cardinality, comp_dim, bs, sparsity, type
                )
            end

            let cardinality = Left(), comp_dim = 1, bs = 2, sparsity = 1.1, type = Float64
                @test_throws ArgumentError(
                    "Field `sparsity` must be between 0 and 1."
                ) Technique(cardinality, comp_dim, bs, sparsity, type)
            end

            let cardinality = Undef(), comp_dim = 1, bs = 2, sparsity = 0.1, type = Float64
                @test_throws ArgumentError(
                    "Cardinality must be of type `Left` or `Right`."
                ) Technique(cardinality, comp_dim, bs, sparsity, type)
            end
        end

        # The keyword constructor validates too
        @test_throws ArgumentError FixedPatternFJLT(; compression_dim=0)
        @test_throws ArgumentError FixedPatternFJLT(; block_size=0)
        @test_throws ArgumentError FixedPatternFJLT(; sparsity=1.1)
        @test_throws ArgumentError FixedPatternFJLT(; cardinality=Undef())

        # Verify external constructor and type 
        for Card in [Left, Right]
            compressor = FJLT(; cardinality=Card())
            typeof(compressor.cardinality) == Card
        end

        for type in [Bool, Int16, Int32, Int64, Float16, Float32, Float64]
            compressor = FJLT(cardinality=Right(), type=type)
            @test compressor.type == type
        end

    end

    @testset "FJLT: CompressorRecipe" begin
        @test_compressor FJLTRecipe
        # test supertype
        @test supertype(FJLTRecipe) == CompressorRecipe
        @test fieldnames(FJLTRecipe) ==
            (:cardinality, :n_rows, :n_cols, :sparsity, :scale, :op, :signs, :padding, :fixed_pattern)
        @test fieldtypes(FJLTRecipe) == (
            Cardinality,
            Int64,
            Int64,
            Float64,
            Float64,
            SparseMatrixCSC,
            BitVector,
            AbstractMatrix,
            Bool,
        )

        # test the constructors
        let card = Left(),
            n_rows = 8,
            n_cols = 3,
            sparsity = .3,
            padded_dim = 8,
            comp_dim = 3,
            block_size = 10,
            type = Float16

            A = rand(n_rows, n_cols)
            recipe = FJLTRecipe(comp_dim, block_size, card, sparsity, A, type)
            @test typeof(recipe) == FJLTRecipe{
                typeof(card), 
                SparseMatrixCSC{type, Int64}, 
                Matrix{type}
            }
            @test recipe.cardinality == Left()
            @test recipe.n_rows == comp_dim
            @test recipe.n_cols == n_rows
            @test recipe.sparsity == sparsity
            @test recipe.scale == type(
                1 / (sqrt(padded_dim) * sqrt(comp_dim) * sqrt(sparsity))
            )
            @test typeof(recipe.op) <: SparseMatrixCSC
            @test eltype(recipe.op) == type
            @test size(recipe.op) == (comp_dim, padded_dim)
            @test typeof(recipe.signs) == BitVector
            @test size(recipe.padding) == (padded_dim, block_size) 
            @test eltype(recipe.padding) == type
            @test !recipe.fixed_pattern
        end

        # test the with sparsity of 0 and non power of 2 row 
        let card = Left(),
            n_rows = 6,
            n_cols = 3,
            sparsity = 0.0,
            padded_dim = 8,
            comp_dim = 3,
            block_size = 10,
            type = Float16

            A = rand(n_rows, n_cols)
            recipe = FJLTRecipe(comp_dim, block_size, card, sparsity, A, type)
            @test typeof(recipe) == FJLTRecipe{
                typeof(card), 
                SparseMatrixCSC{type, Int64}, 
                Matrix{type}
            }
            @test recipe.cardinality == Left()
            @test recipe.n_rows == comp_dim
            @test recipe.n_cols == n_rows
            @test recipe.sparsity == .25 * log(size(A,1))^2 / n_rows 
            sparsity = recipe.sparsity
            @test recipe.scale == type(
                1 / (sqrt(padded_dim) * sqrt(comp_dim) * sqrt(sparsity))
            )
            @test typeof(recipe.op) <: SparseMatrixCSC
            @test eltype(recipe.op) == type
            @test size(recipe.op) == (comp_dim, padded_dim)
            @test typeof(recipe.signs) == BitVector
            @test size(recipe.padding) == (padded_dim, block_size) 
            @test eltype(recipe.padding) == type
            @test !recipe.fixed_pattern
        end

        # test the with sparsity of 0 and non power of 2 row 
        let card = Right(),
            n_rows = 3,
            n_cols = 6,
            sparsity = 0.0,
            padded_dim = 8,
            comp_dim = 3,
            block_size = 10,
            type = Float16

            A = rand(n_rows, n_cols)
            recipe = FJLTRecipe(comp_dim, block_size, card, sparsity, A, type)
            @test typeof(recipe) == FJLTRecipe{
                typeof(card), 
                SparseMatrixCSC{type, Int64}, 
                Matrix{type}
            }
            @test recipe.cardinality == Right()
            @test recipe.n_rows == n_cols
            @test recipe.n_cols == comp_dim 
            @test recipe.sparsity == .25 * log(size(A, 2))^2 / n_cols
            sparsity = recipe.sparsity
            @test recipe.scale == type(
                1 / (sqrt(padded_dim) * sqrt(comp_dim) * sqrt(sparsity))
            )
            @test typeof(recipe.op) <: SparseMatrixCSC
            @test eltype(recipe.op) == type
            @test size(recipe.op) == (padded_dim, comp_dim)
            @test typeof(recipe.signs) == BitVector
            @test size(recipe.padding) == (block_size, padded_dim) 
            @test eltype(recipe.padding) == type
            @test !recipe.fixed_pattern
        end

    end

    @testset "FJLT: Complete Compressor" begin
        # test with left compressor
        let card = Left(),
            n_rows = 10,
            n_cols = 10,
            c_dim = 4,
            sp = .3,
            type = Float16,
            A = rand(n_rows, n_cols),
            compressor_recipe = complete_compressor(
                FJLT(; cardinality=card, compression_dim=c_dim, sparsity=sp, type=type), A
            )

            # Test the values and types
            @test compressor_recipe.cardinality == card
            @test compressor_recipe.n_rows == c_dim
            @test compressor_recipe.n_cols == n_rows 
            @test compressor_recipe.sparsity == sp 
            @test compressor_recipe.scale == type(1 / (sqrt(4) * sqrt(.3) * sqrt(16)))
            @test typeof(compressor_recipe.op) <: SparseMatrixCSC
            @test typeof(compressor_recipe.signs) == BitVector
            @test typeof(compressor_recipe.padding) == Matrix{type}
        end

        # test the with sparsity of 0 and non power of 2 row 
        let card = Right(),
            n_rows = 3,
            n_cols = 6,
            sparsity = 0.3,
            padded_dim = 8,
            comp_dim = 3,
            block_size = 10,
            type = Float16

            A = rand(n_rows, n_cols)
            recipe = FJLTRecipe(comp_dim, block_size, card, sparsity, A, type)
            @test typeof(recipe) == FJLTRecipe{
                typeof(card), 
                SparseMatrixCSC{type, Int64}, 
                Matrix{type}
            }
            @test recipe.cardinality == Right()
            @test recipe.n_rows == n_cols
            @test recipe.n_cols == comp_dim 
            @test recipe.sparsity == sparsity 
            @test recipe.scale == type(
                1 / (sqrt(padded_dim) * sqrt(comp_dim) * sqrt(sparsity))
            )
            @test typeof(recipe.op) <: SparseMatrixCSC
            @test eltype(recipe.op) == type
            @test size(recipe.op) == (padded_dim, comp_dim)
            @test typeof(recipe.signs) == BitVector
            @test size(recipe.padding) == (block_size, padded_dim) 
            @test eltype(recipe.padding) == type
        end

        # test with right compressor
        let card = Right(),
            n_rows = 10,
            n_cols = 10,
            c_dim = 4,
            sp = .3,
            type = Float16,
            A = rand(n_rows, n_cols),
            compressor_recipe = complete_compressor(
                FJLT(; cardinality=card, compression_dim=c_dim, sparsity=sp, type=type), A
            )

            # Test the values and types
            @test compressor_recipe.cardinality == card
            @test compressor_recipe.n_rows == n_cols 
            @test compressor_recipe.n_cols == c_dim
            @test compressor_recipe.sparsity == sp 
            @test compressor_recipe.scale == type(1 / (sqrt(4) * sqrt(.3) * sqrt(16)))
            @test typeof(compressor_recipe.op) <: SparseMatrixCSC
            @test typeof(compressor_recipe.signs) == BitVector
            @test typeof(compressor_recipe.padding) == Matrix{type}
        end

    end

    @testset "FJLT: Update Compressor" begin
        # test with left compressor
        let card = Left(),
            n_rows = 10,
            n_cols = 10,
            c_dim = 4,
            sp = .3,
            type = Float16,
            A = rand(n_rows, n_cols),
            compressor_recipe = complete_compressor(
                FJLT(; cardinality=card, compression_dim=c_dim, sparsity=sp, type=type), A
            )

            # copy to test that the compressor has changed
            oldmat = deepcopy(compressor_recipe.op)
            oldsigns = deepcopy(compressor_recipe.signs)
            update_compressor!(compressor_recipe)
            # Test the values and types
            @test compressor_recipe.cardinality == card
            @test compressor_recipe.n_rows == c_dim
            @test compressor_recipe.sparsity == sp 
            @test compressor_recipe.n_cols == 10 
            @test compressor_recipe.op != oldmat
            @test compressor_recipe.signs != oldsigns
        end

        # test with right compressor
        let card = Right(),
            n_rows = 10,
            n_cols = 10,
            c_dim = 4,
            sp = .3,
            type = Float16,
            A = rand(n_rows, n_cols),
            compressor_recipe = complete_compressor(
                FJLT(; cardinality=card, compression_dim=c_dim, sparsity=sp, type=type), A
            )

            # copy to test that the compressor has changed
            oldmat = deepcopy(compressor_recipe.op)
            oldsigns = deepcopy(compressor_recipe.signs)
            update_compressor!(compressor_recipe)
            # Test the values and types
            @test compressor_recipe.cardinality == card
            @test compressor_recipe.n_rows == 10 
            @test compressor_recipe.n_cols == c_dim
            @test compressor_recipe.sparsity == sp 
            @test compressor_recipe.op != oldmat
            @test compressor_recipe.signs != oldsigns
        end

        # Textbook FJLT resamples both the sparsity pattern and nonzero values.
        let A = rand(16, 10),
            recipe = complete_compressor(
                FJLT(;
                    cardinality=Left(),
                    compression_dim=4,
                    sparsity=0.5,
                    type=Float64,
                ),
                A,
            )

            old_op = recipe.op
            old_colptr = copy(recipe.op.colptr)
            old_rowval = copy(recipe.op.rowval)
            update_compressor!(recipe)
            @test recipe.op !== old_op
            @test recipe.op.colptr != old_colptr || recipe.op.rowval != old_rowval
        end

        # FixedPatternFJLT preserves sparse locations and updates without allocating.
        let A = rand(16, 10),
            recipe = complete_compressor(
                FixedPatternFJLT(;
                    cardinality=Left(),
                    compression_dim=4,
                    sparsity=0.5,
                    type=Float64,
                ),
                A,
            )

            update_compressor!(recipe)
            old_op = recipe.op
            old_colptr = copy(recipe.op.colptr)
            old_rowval = copy(recipe.op.rowval)
            old_values = copy(nonzeros(recipe.op))
            allocs = @allocated update_compressor!(recipe)
            @test recipe.fixed_pattern
            @test allocs == 0
            @test recipe.op === old_op
            @test recipe.op.colptr == old_colptr
            @test recipe.op.rowval == old_rowval
            @test nonzeros(recipe.op) != old_values
        end

    end

    # Test multimplcations with left compressors
    # Here we want to test the multiplication with matrices and vectors in the 
    # transposed and normal orientations for both the three and five argument mul!
    @testset "FJLT: Left Multiplication" begin
        # Do left multiplicatin from the left side
        # test left multiplication from the left with power of 2
        let n_rows = 8,
            pad_dim = n_rows,
            n_cols = 6,
            comp_dim = 2,
            A = rand(n_rows, n_cols)
            S = complete_compressor(
                FJLT(
                    block_size = 2,
                    compression_dim = comp_dim
                ), 
                A
            )
            H = hadamard(pad_dim)
            SA = rand(comp_dim, n_cols)
            SAc = deepcopy(SA)
            Sy = rand(comp_dim)
            Syc = deepcopy(Sy)

            mul!(SA, S, A, 2.0, 1.0)
            @test SA ≈ SAc + S.op * (H * (ifelse.(S.signs, 1, -1) .* A) * 2 * S.scale)
            mul!(Sy, S, A[:, 1], 2.0, 1.0)
            @test Syc ≈ Syc + S.op * (H * (ifelse.(S.signs, 1, -1) .* A[:,1]) * 2 * S.scale)
        end

        # test left multiplication from the left with nonpower of 2
        let n_rows = 10,
            pad_dim = 16,
            n_cols = 6,
            comp_dim = 2,
            A = rand(n_rows, n_cols)
            S = complete_compressor(
                FJLT(
                    block_size = 2,
                    compression_dim = comp_dim
                ), 
                A
            )
            H = hadamard(pad_dim)
            pad_mat = zeros(pad_dim, n_cols)
            pad_vec = zeros(pad_dim)
            SA = rand(comp_dim, n_cols)
            SAc = deepcopy(SA)
            Sy = rand(comp_dim)
            Syc = deepcopy(Sy)

            mul!(SA, S, A, 2.0, 1.0)
            pad_mat[1:n_rows, :] = A
            pad_res = S.op * (H * (ifelse.(S.signs, 1, -1) .* pad_mat) * 2 * S.scale)
            @test SA ≈ SAc + pad_res[1:comp_dim, :]
            pad_vec[1:n_rows] = A[:, 1]
            pad_res = S.op * (H * (ifelse.(S.signs, 1, -1) .* pad_vec) * 2 * S.scale)
            mul!(Sy, S, A[:, 1], 2.0, 1.0)
            @test Sy ≈ Syc + pad_res[1:comp_dim]
        end

        # Do left multiplication back from right side
        # test left multiplication from the left with power of 2
        let n_rows = 8,
            pad_dim = n_rows,
            n_cols = 2,
            comp_dim = 2,
            A = rand(n_rows, n_cols)
            S = complete_compressor(
                FJLT(
                    block_size = 2,
                    compression_dim = comp_dim
                ), 
                A
            )
            H = hadamard(pad_dim)
            SA = rand(n_rows, n_rows)
            SAc = deepcopy(SA)
            Sy = rand(n_rows)
            Syc = deepcopy(Sy)

            mul!(SA, A, S, 2.0, 1.0)
            testm = SAc + (A * S.op * H) * Diagonal(ifelse.(S.signs, 1, -1)) * 2 * S.scale
            @test SA ≈ testm
            mul!(Sy', A[1, :]', S, 2.0, 1.0)
            testv = Syc' + A[1, :]' * S.op * H * Diagonal(ifelse.(S.signs, 1, -1)) * 2 * S.scale
            @test Sy ≈ testv'
        end

        # test left multiplication from the left with nonpower of 2
        let n_rows = 10,
            pad_dim = 16,
            n_cols = 2,
            comp_dim = 2
            A = rand(n_rows, n_cols)
            S = complete_compressor(
                FJLT(
                    block_size = 2,
                    compression_dim = comp_dim
                ), 
                A
            )
            H = hadamard(pad_dim)
            SA = rand(n_rows, size(S, 2))
            SAc = deepcopy(SA)
            Sy = rand(size(S, 2))
            Syc = deepcopy(Sy)
            
            # Test matrix multiplication
            mul!(SA, A, S, 2.0, 1.0)
            pad_res =  A * S.op * H * Diagonal(ifelse.(S.signs, 1, -1)) * S.scale
            @test SA ≈ SAc + 2 * pad_res[:, 1:size(A,1)]
            # Test vector multiplication
            mul!(Sy', A[1, :]', S, 2.0, 1.0)
            pad_res = A[1, :]' * S.op * H * Diagonal(ifelse.(S.signs, 1, -1)) * S.scale 
            @test Sy ≈ Syc + 2 * pad_res[1:size(A, 1)]
        end
    
    end

    # Test multimplcations with right compressors
    # Here we want to test the multiplication with matrices and vectors in the 
    # transposed and normal orientations for both the three and five argument mul!
    @testset "FJLT: Right Multiplication" begin
        # Do right multiplicatin from the left side
        # test right multiplication from the left with power of 2
        let n_rows = 2,
            n_cols = 8,
            comp_dim = 2,
            pad_dim = n_cols,
            A = rand(n_rows, n_cols)
            S = complete_compressor(
                FJLT(
                        cardinality = Right(),
                        compression_dim = comp_dim,
                        sparsity = .5,
                        block_size = 2,
                ), 
                A
            )
            H = hadamard(pad_dim)
            SA = rand(n_cols, n_cols)
            SAc = deepcopy(SA)
            Sy = rand(n_cols)
            Syc = deepcopy(Sy)

            mul!(SA, S, A, 2.0, 1.0)
            @test SA ≈ SAc + Diagonal(ifelse.(S.signs, 1, -1)) * H * S.op * A * S.scale * 2
            mul!(Sy, S, A[:, 1], 2.0, 1.0)
            @test Sy ≈ Syc + (ifelse.(S.signs, 1, -1) .* H * S.op * A[:,1]) * 2 * S.scale
        end

        # test right multiplication from the left with nonpower of 2
        let n_rows = 2;
            n_cols = 10;
            comp_dim = 2;
            pad_dim = 16;
            A = rand(n_rows, n_cols)
            S = complete_compressor(
                FJLT(
                        cardinality = Right(),
                        compression_dim = comp_dim,
                        sparsity = .5,
                        block_size = 2
                ), 
                A
            )
            H = hadamard(pad_dim)
            SA = rand(n_cols, n_cols)
            SAc = deepcopy(SA)
            Sy = rand(n_cols)
            Syc = deepcopy(Sy)

            mul!(SA, S, A, 2.0, 1.0)
            pad_res = ifelse.(S.signs, 1, -1) .* H * S.op * A * 2 * S.scale
            @test SA ≈ SAc + pad_res[1:size(S, 1), :]
            pad_res = ifelse.(S.signs, 1, -1) .* H * S.op * A[:, 1] * 2 * S.scale
            mul!(Sy, S, A[:, 1], 2.0, 1.0)
            @test Sy ≈ Syc + pad_res[1:size(S,1)]
        end

        # Do right multiplication back from right side
          # test right multiplication from the left with power of 2
          let n_cols = 8,
            n_rows = 2,
            comp_dim = 2,
            pad_dim = n_cols,
            A = rand(n_rows, n_cols)
            S = complete_compressor(
                FJLT(
                        cardinality = Right(),
                        compression_dim = comp_dim,
                        sparsity = .5,
                ), 
                A
            )
            H = hadamard(pad_dim)
            SA = rand(n_rows, comp_dim)
            SAc = deepcopy(SA)
            Sy = rand(comp_dim)
            Syc = deepcopy(Sy)

            mul!(SA, A, S, 2.0, 1.0)
            testm = SAc + A * Diagonal(ifelse.(S.signs, 1, -1)) * H * S.op * 2 * S.scale
            @test SA ≈ testm
            mul!(Sy', A[1, :]', S, 2.0, 1.0)
            testv = A[1, :]' * Diagonal(ifelse.(S.signs, 1, -1)) * H * S.op * 2 * S.scale
            @test Sy ≈ Syc + testv'
        end

        # test right multiplication from the left with nonpower of 2
        let n_cols = 10,
            n_rows = 2,
            comp_dim = 2,
            pad_dim = 16,
            A = rand(n_rows, n_cols)
            S = complete_compressor(
                FJLT(
                        cardinality = Right(),
                        compression_dim = comp_dim,
                        sparsity = .5,
                        block_size = 2,
                ), 
                A
            )
            H = hadamard(pad_dim)
            SA = rand(n_rows, size(S, 2))
            SAc = deepcopy(SA)
            Sy = rand(size(S, 2))
            Syc = deepcopy(Sy)
            pad_mat = zeros(n_rows, pad_dim)
            pad_vec = zeros(pad_dim)
            
            # Test matrix multiplication
            mul!(SA, A, S, 2.0, 1.0)
            pad_mat[:, 1:n_cols] = A
            pad_res =  pad_mat * Diagonal(ifelse.(S.signs, 1, -1)) * H * S.op * S.scale
            @test SA ≈ SAc + 2 * pad_res[:, 1:size(A,1)]
            # Test vector multiplication
            mul!(Sy', A[1, :]', S, 2.0, 1.0)
            pad_vec[1:n_cols] =  A[1, :]
            pad_res = pad_vec' * Diagonal(ifelse.(S.signs, 1, -1)) * H * S.op * S.scale
            @test Sy ≈ Syc + 2 * pad_res[1:size(A, 1)]
        end

    end

    # FixedPatternFJLT returns an FJLTRecipe, so it shares the mul! methods with FJLT and
    # only update_compressor! differs. Check both cardinalities after an update, so that
    # mul! uses the resampled values in the preserved pattern.
    @testset "FixedPatternFJLT: Update and Multiplication" begin
        n, n_other, comp_dim, block_size = 10, 7, 4, 3
        pad_dim = 16
        H = hadamard(pad_dim)

        # Right cardinality: pattern preserved and allocation-free updates
        let A = rand(n_other, n),
            S = complete_compressor(
                FixedPatternFJLT(;
                    cardinality=Right(),
                    compression_dim=comp_dim,
                    block_size=block_size,
                    sparsity=0.5,
                ),
                A,
            )

            @test S.fixed_pattern
            update_compressor!(S)
            old_op = S.op
            old_colptr = copy(S.op.colptr)
            old_rowval = copy(S.op.rowval)
            old_values = copy(nonzeros(S.op))
            old_signs = copy(S.signs)
            @test (@allocated update_compressor!(S)) == 0
            @test S.op === old_op
            @test S.op.colptr == old_colptr
            @test S.op.rowval == old_rowval
            @test nonzeros(S.op) != old_values
            @test S.signs != old_signs

            # A * S through mul!
            AS = rand(n_other, comp_dim)
            ASc = copy(AS)
            mul!(AS, A, S, 2.0, 1.0)
            pad_mat = zeros(n_other, pad_dim)
            pad_mat[:, 1:n] = A
            ref = pad_mat * Diagonal(ifelse.(S.signs, 1, -1)) * H * S.op * S.scale
            @test AS ≈ ASc + 2 * ref
        end

        # Left cardinality: S * A through mul! after an update
        let A = rand(n, n_other),
            S = complete_compressor(
                FixedPatternFJLT(;
                    cardinality=Left(),
                    compression_dim=comp_dim,
                    block_size=block_size,
                    sparsity=0.5,
                ),
                A,
            )

            update_compressor!(S)
            SA = rand(comp_dim, n_other)
            SAc = copy(SA)
            mul!(SA, S, A, 2.0, 1.0)
            pad_mat = zeros(pad_dim, n_other)
            pad_mat[1:n, :] = A
            ref = S.op * (H * (ifelse.(S.signs, 1, -1) .* pad_mat)) * S.scale
            @test SA ≈ SAc + 2 * ref
        end
    end

end

@testset "FJLT: Recipe Concreteness" begin
    Random.seed!(21)
    A = rand(40, 10)
    for card in CARDINALITIES
        S = complete_compressor(FJLT(compression_dim=5, cardinality=card), A)
        @test nonconcrete_fields(S) == Symbol[]
    end
end

@testset "FJLT: Allocations" begin
    Random.seed!(5)
    A = rand(200, 100)

    S = complete_compressor(FJLT(compression_dim=10, block_size=16, cardinality=Left()), A)
    C = zeros(size(S, 1), size(A, 2))
    @test_no_allocations mul!(C, S, A, 1.0, 0.0)

    S = complete_compressor(FJLT(compression_dim=10, block_size=16, cardinality=Right()), A)
    C = zeros(size(A, 1), size(S, 2))
    @test_no_allocations mul!(C, A, S, 1.0, 0.0)
end

@testset "FixedPatternFJLT: Recipe Concreteness" begin
    Random.seed!(21)
    A = rand(40, 10)
    for card in CARDINALITIES
        S = complete_compressor(FixedPatternFJLT(compression_dim=5, cardinality=card), A)
        @test nonconcrete_fields(S) == Symbol[]
    end
end

@testset "FixedPatternFJLT: Allocations" begin
    Random.seed!(5)
    A = rand(200, 100)

    S = complete_compressor(FixedPatternFJLT(compression_dim=10, block_size=16, cardinality=Left()), A)
    C = zeros(size(S, 1), size(A, 2))
    @test_no_allocations mul!(C, S, A, 1.0, 0.0)

    S = complete_compressor(FixedPatternFJLT(compression_dim=10, block_size=16, cardinality=Right()), A)
    C = zeros(size(A, 1), size(S, 2))
    @test_no_allocations mul!(C, A, S, 1.0, 0.0)

    for card in CARDINALITIES
        S = complete_compressor(FixedPatternFJLT(compression_dim=10, block_size=16, cardinality=card), A)
        @test_no_allocations update_compressor!(S)
    end
end

end
