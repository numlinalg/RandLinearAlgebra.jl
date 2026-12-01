module approximators_abstract_types
include("../test_helpers/preamble.jl")
using .MockApproximators

########################################
# Tests for Approximator Abstract Types
########################################
@testset "Approximator Abstract Types" begin
    @test isdefined(Main, :Approximator)
    @test isdefined(Main, :ApproximatorRecipe)
    @test isdefined(Main, :ApproximatorAdjoint)
end

@testset "Approximator Completion Errors" begin
    A = ones(2,2)
        
    @test_throws ArgumentError complete_approximator(MockApproximator(), A)
end

@testset "Approximator Completion" begin
    A =ones(2, 2)

    approx = complete_approximator(MockCompleteApproximator(), A) 
    @test approx isa MockApproximatorRecipe
    @test size(approx) == size(A)
end

end
