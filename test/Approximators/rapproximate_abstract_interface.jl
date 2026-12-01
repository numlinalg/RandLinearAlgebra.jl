module rapproximate_abstract_interface
include("../test_helpers/preamble.jl")
using .MockApproximators

########################################
# Tests for rapproximator Errors 
########################################
@testset "rapproximate Errors" begin 

    let A = ones(2, 2), 
        approx = MockApproximatorRecipe(2, 2)

        @test_throws ArgumentError rapproximate!(approx, A)
    end

    let A = ones(2, 2),
        approx = MockCompleteApproximator()

        # Error thrown because rapproximate! not defined for Recipe 
        @test_throws ArgumentError rapproximate(approx, A)
    end
end

########################################
# Tests for rapproximator 
########################################

@testset "rapproximate Interface" begin

    let A=ones(2, 2),
        approx = MockRapproxApproximatorRecipe(2, 2, false)

        @test isnothing(rapproximate!(approx, A))
        @test approx.status
    end

    let A=ones(2, 2),
        approx = MockRapproxApproximator()

        
        approx_recipe = rapproximate(approx, A)
        @test approx_recipe isa MockRapproxApproximatorRecipe
        @test approx_recipe.status
    end

end
end 