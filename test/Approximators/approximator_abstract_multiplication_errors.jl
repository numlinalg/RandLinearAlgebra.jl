module approximator_abstract_multiplication_errors
include("../test_helpers/preamble.jl")
using .MockApproximators

#####################
# Testing Parameters
#####################
s_rows = 3
s_cols = 4

@testset "Approximator Recipe Multiplication Errors" begin 
    # Test Set Parameters 
    x = ones(2)
    y = ones(2)
    A = ones(2, 2)
    C = ones(2, 2) 

    # Five argument muls 
    @test_throws ArgumentError mul!(C, MockApproximatorRecipe(s_rows, s_cols), A, 1.0, 1.0)
    @test_throws ArgumentError mul!(C, A, MockApproximatorRecipe(s_rows, s_cols), 1.0, 1.0)
    @test_throws ArgumentError mul!(x, MockApproximatorRecipe(s_rows, s_cols), y, 1.0, 1.0)
    @test_throws ArgumentError mul!(x, y, MockApproximatorRecipe(s_rows, s_cols), 1.0, 1.0)

    # Three argument muls 
    @test_throws ArgumentError mul!(C, MockApproximatorRecipe(s_rows, s_cols), A)
    @test_throws ArgumentError mul!(C, A, MockApproximatorRecipe(s_rows, s_cols))
    @test_throws ArgumentError mul!(x, MockApproximatorRecipe(s_rows, s_cols), y)
    @test_throws ArgumentError mul!(x, y, MockApproximatorRecipe(s_rows, s_cols))

    # Binary muls 
    @test_throws ArgumentError MockApproximatorRecipe(s_rows, s_cols)*A 
    @test_throws ArgumentError A*MockApproximatorRecipe(s_rows, s_cols) 
    @test_throws ArgumentError MockApproximatorRecipe(s_rows, s_cols)*y
    @test_throws ArgumentError y*MockApproximatorRecipe(s_rows, s_cols)

    # Five argument muls for adjoint 
    @test_throws ArgumentError mul!(C, MockApproximatorRecipe(s_rows, s_cols)', A, 1.0, 1.0)
    @test_throws ArgumentError mul!(C, A, MockApproximatorRecipe(s_rows, s_cols)', 1.0, 1.0)
    @test_throws ArgumentError mul!(y, MockApproximatorRecipe(s_rows, s_cols)', x, 1.0, 1.0)
    @test_throws ArgumentError mul!(x, y, MockApproximatorRecipe(s_rows, s_cols)', 1.0, 1.0)

    # Three arguments muls for adjoint 
    @test_throws ArgumentError mul!(C, MockApproximatorRecipe(s_rows, s_cols)', A)
    @test_throws ArgumentError mul!(C, A, MockApproximatorRecipe(s_rows, s_cols)')
    @test_throws ArgumentError mul!(y, MockApproximatorRecipe(s_rows, s_cols)', x)
    @test_throws ArgumentError mul!(y, x, MockApproximatorRecipe(s_rows, s_cols)')

    # Binary muls 
    @test_throws ArgumentError MockApproximatorRecipe(s_rows, s_cols)'*A 
    @test_throws ArgumentError A*MockApproximatorRecipe(s_rows, s_cols)' 
    @test_throws ArgumentError MockApproximatorRecipe(s_rows, s_cols)'*y
    @test_throws ArgumentError y*MockApproximatorRecipe(s_rows, s_cols)' 
end

end
