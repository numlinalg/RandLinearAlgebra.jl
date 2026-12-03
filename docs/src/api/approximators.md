# Approximators 
```@contents
Pages = ["approximators.md"]
```

## Abstract Types
```@docs
Approximator

ApproximatorRecipe

ApproximatorAdjoint

RandLinearAlgebra.RangeApproximator

RangeApproximatorRecipe

GeneralizedNystromCore

GeneralizedNystromCoreRecipe

GeneralizedNystromCoreAdjoint

```

## Range Approximator Structures
```@docs
RandSVD

RandSVDRecipe

RangeFinder

RangeFinderRecipe

```

## General Oblique Approximators
```@docs
GeneralizedNystrom

GeneralizedNystromRecipe

CUR

CURRecipe
```
### Core Structures
```@docs
CrossApproximation

CrossApproximationRecipe
```

## Exported Functions
```@docs
complete_approximator

rapproximate

rapproximate!
```

## Internal Functions
```@docs
RandLinearAlgebra.rand_power_it

RandLinearAlgebra.rand_ortho_it

RandLinearAlgebra.complete_core

RandLinearAlgebra.update_core!

RandLinearAlgebra.core_input

RandLinearAlgebra.complete_operator

RandLinearAlgebra.validate_column_operator

RandLinearAlgebra.validate_row_operator

RandLinearAlgebra._cross_left_mul!

RandLinearAlgebra._cross_right_mul!

RandLinearAlgebra._cross_left_block!

RandLinearAlgebra._cross_right_block!

```
