# Mock 2: `MockApproximators`

Part of the [test mock consolidation](overview.md). Risk: low.

## Current status

- **State:** Plan approved (2026-12-01). Increment 1 stub and migrations written on
  `vp/test-mocks-approximator` (uncommitted); full suite passed (3250/3250). Awaiting
  approval of the stub and migrations.
- **Next step:** Approve and commit Increment 1, then the Increment 2 stub gate.
- **Last updated:** 2026-12-01

!!! warning "Before opening a PR"
    Delete `docs/src/dev/` and remove the `Development` entry from `pages` in
    `docs/make.jl`. These plan docs must not be merged.

## Goal

Share the `Approximator` and `ApproximatorRecipe` stubs that six test files define locally.
The sized copies (`n_rows`, `n_cols`) mirror Mock 1. The `code::Int64` copies exist only to
record whether `complete_approximator` and `rapproximate!` ran; they become working tiers
with a `status::Bool`, as `MockUpdateCompressorRecipe` does. `src/Approximators.jl` defines
`size` on `ApproximatorRecipe` via `n_rows` and `n_cols`, so every recipe tier carries them.

## Current stubs

| File | Local types | Methods added mid-file |
|:-----|:------------|:-----------------------|
| `Approximators/approximator_abstract_adjoint.jl` | `TestApproximatorRecipe(n_rows, n_cols)` | none |
| `Approximators/approximator_abstract_multiplication.jl` | `TestApproximatorRecipe(n_rows, n_cols)` | 5-arg `mul!` (lines 64-69) |
| `Compressors/compressor_abstract_dimchecks.jl` | `TestApproximatorRecipe(n_rows, n_cols)` | none |
| `Approximators/approximator_abstract_types.jl` | `TestApproximator`, immutable `TestApproximatorRecipe(code)` | `complete_approximator` (lines 32-33) |
| `Approximators/rapproximate_abstract_interface.jl` | `TestApproximator`, `TestApproximatorRecipe(code)` | `complete_approximator` (line 12, before all tests), `rapproximate!` (lines 38-41) |
| `Approximators/approximator_error_abstract_types.jl` | `TestApproximator` (unused), empty `TestApproximatorRecipe`, error types | error methods on local error types (lines 45-57) |

Out of scope: `TestRangeApproximatorRecipe <: RangeApproximatorRecipe` in
`RangeApproximator/range_finder_helpers.jl` (see Mock 3) and the `ApproximatorError` /
`ApproximatorErrorRecipe` stubs (see Mock 8).

## Types

All recipe types are mutable, with `n_rows::Int64` and `n_cols::Int64`.

| Type | Tier | Extra fields | Methods defined | Replaces |
|:-----|:-----|:-------------|:----------------|:---------|
| `MockApproximator` | inert | none | none | `TestApproximator` in `types`, `rapproximate_interface` errors, `error_types` |
| `MockApproximatorRecipe` | inert | none | none | `adjoint`, `dimchecks`, `error_types`, error section of `multiplication`, `rapproximate_interface` errors |
| `MockMul5ApproximatorRecipe` | 5-arg `mul!` | none | left 5-arg `mul!` fills `-1`, right fills `-2` | 5-arg section of `multiplication` |
| `MockCompleteApproximator` | complete | none | `complete_approximator(_, A)` returns `MockApproximatorRecipe(size(A)...)` | `TestApproximator` in `types` completion test and `rapproximate` error test |
| `MockRapproxApproximator` | rapproximate | none | `complete_approximator(_, A)` returns `MockRapproxApproximatorRecipe(size(A)..., false)` | `TestApproximator` in `rapproximate` interface test |
| `MockRapproxApproximatorRecipe` | rapproximate | `status::Bool` | `rapproximate!` sets `status` to `true`, returns `nothing` | `TestApproximatorRecipe(code)` in `rapproximate` interface test |

## Files

| File | Purpose | Change | Est. lines |
|:-----|:--------|:-------|:-----------|
| `test/test_helpers/mocks/mock_approximators.jl` | `MockApproximators` module | New | ~120 |
| `test/test_helpers/preamble.jl` | Shared preamble | Add `include("mocks/mock_approximators.jl")` | +1 |
| `docs/make.jl` | Render mock docstrings | `include` the mock file, add `MockApproximators` to `modules` | +2 |
| `docs/src/developer/test_mocks.md` | Developer guide | Drop the "only compressor mocks" note; add a `MockApproximators` section and `@docs` blocks | +40 |
| `Approximators/approximator_abstract_adjoint.jl` | Adjoint tests | Drop local struct, `using .MockApproximators` (pilot) | -4 |
| `Compressors/compressor_abstract_dimchecks.jl` | Dimension checks | Drop local `TestApproximatorRecipe` | -4 |
| `Approximators/approximator_error_abstract_types.jl` | Error fallbacks | Use `MockApproximatorRecipe(2, 2)`; local error types stay | -2 |
| `Approximators/approximator_abstract_multiplication.jl` | Mixed-tier mul tests (210 lines) | Split into the two files below, then delete | -5 net |
| `Approximators/approximator_abstract_multiplication_errors.jl` | Fallback `ArgumentError`s | Moved from old lines 1-57, minus the local struct and constructor | ~55 (file size) |
| `Approximators/approximator_abstract_multiplication_5arg.jl` | 5-arg, 3-arg, adjoint and binary `*` dispatch | Moved from old lines 59-210, minus the two local `mul!` methods, plus a module header | ~150 (file size) |
| `Approximators/approximator_abstract_types.jl` | Completion fallback and dispatch | Use `MockApproximator`, `MockCompleteApproximator` | -6 |
| `Approximators/rapproximate_abstract_interface.jl` | `rapproximate` fallback and dispatch | Use the inert, complete and rapproximate tiers | -10 |

## Functions (in `mock_approximators.jl`)

| Definition | Reason | Est. lines |
|:-----------|:-------|:-----------|
| Module header, imports, exports | Imports `mul!`, `complete_approximator`, `rapproximate!` | 10 |
| `MockApproximator` | Inert technique stub | 6 |
| `MockApproximatorRecipe` | Inert tier, shared by 5 test files | 12 |
| `MockMul5ApproximatorRecipe` + two `mul!` | 5-arg layer of the mul dispatch ladder | 35 |
| `MockCompleteApproximator` + `complete_approximator` | Completion dispatch, returns an inert recipe | 15 |
| `MockRapproxApproximator` + `complete_approximator` | `rapproximate` dispatch through completion | 15 |
| `MockRapproxApproximatorRecipe` + `rapproximate!` | `rapproximate!` dispatch | 20 |

No `Mul3` tier: the approximator tests have no 3-arg section, and in `src/Approximators.jl`
every 3-arg, adjoint and binary `*` method reduces to the 5-arg methods.

## Increments (each a commit point)

1. Module, preamble include, docs wiring, inert tier. Migrate `adjoint` (pilot),
   `dimchecks`, `error_types`.
2. `Mul5` tier. Split `multiplication`.
3. `Complete` and `Rapprox` tiers. Migrate `types` and `rapproximate_interface`.

Run the full suite after Increment 1 (preamble change) and after Increment 3.

## Increment 1 migration outline

Each file keeps its own module and preamble include, adds `using .MockApproximators`, and
replaces `TestApproximatorRecipe` with `MockApproximatorRecipe`. No test checks change.

- `approximator_abstract_adjoint.jl` (pilot): delete the local struct (lines 7-10). Rename
  the type in the four constructors and the four `typeof` checks, e.g.
  `ApproximatorAdjoint{MockApproximatorRecipe}`.
- `compressor_abstract_dimchecks.jl`: add `using .MockApproximators` next to
  `using .MockCompressors`. Delete the local struct (lines 8-11). Construct
  `P = MockApproximatorRecipe(s, n_rows)`.
- `approximator_error_abstract_types.jl`: delete the unused `TestApproximator` (line 8) and
  the empty `TestApproximatorRecipe` (line 9). Replace each `TestApproximatorRecipe()` with
  `MockApproximatorRecipe(2, 2)`, matching `A`, and change the recipe argument in the two
  local error methods (lines 47, 52) to `approx::MockApproximatorRecipe`. The error types,
  their methods and the `import` line stay: those methods extend the library for local error
  types, not the mock.

## Increment 2 migration outline

Split `approximator_abstract_multiplication.jl`, then delete it. Each new file keeps its own
module (named after the file), includes the preamble, adds `using .MockApproximators`, and
defines `s_rows = 3` and `s_cols = 4`. The local struct and the zero-argument constructor are
dropped; tests construct `Mock*ApproximatorRecipe(s_rows, s_cols)` directly.

- `..._multiplication_errors.jl` (old lines 1-57): `MockApproximatorRecipe(s_rows, s_cols)`
  in place of each `TestApproximatorRecipe()`. Checks are unchanged.
- `..._multiplication_5arg.jl` (old lines 59-210): `MockMul5ApproximatorRecipe`. Drop the
  two `mul!` definitions (old lines 63-69), which now live in the mock, and keep `c_rows`,
  `c_cols`, `a_rows`, `a_cols`. The testset still checks the 3-arg, adjoint and binary
  paths, which reduce to the 5-arg methods.

## Increment 3 migration outline

Both files drop their local types, their local methods and the
`import RandLinearAlgebra: ...` line, which was only needed to extend the functions.

- `approximator_abstract_types.jl`: the fallback test uses `MockApproximator()`. The
  completion test uses `MockCompleteApproximator()` and checks
  `approx isa MockApproximatorRecipe` and `size(approx) == size(A)` in place of
  `approx.code == 1` (decision 2).
- `rapproximate_abstract_interface.jl`:
  - Errors testset: `rapproximate!(MockApproximatorRecipe(2, 2), A)` and
    `rapproximate(MockCompleteApproximator(), A)` both throw `ArgumentError`. The second
    still fails in `rapproximate!`, not in completion, as before.
  - Interface testset: `rapproximate!(MockRapproxApproximatorRecipe(2, 2, false), A)` returns
    `nothing` and sets `status`; `rapproximate(MockRapproxApproximator(), A)` returns a
    `MockRapproxApproximatorRecipe` with `status == true`. `code == 2` becomes `status`.
  - The file no longer depends on top-level order: the old `rapproximate!` was defined
    between the two testsets.

Decision for both: `status` has no default, as in `MockUpdateCompressorRecipe`.

## Decisions (approved 2026-12-01, user)

All three were accepted as recommended.

1. **Do not split `types` and `rapproximate_interface`.** Each uses two or three
   tiers, but all are defined in the mock, so nothing is extended mid-file and test order no
   longer matters. The files are 43 and 62 lines. `multiplication` is split anyway, to match
   the compressor side. The overview's tier rule was reworded to match.
2. **`status`, not `code`.** `status::Bool` plus `size` checks, as above. The rejected
   alternative was a `code::Int64` field on the working tiers, which keeps the checks
   textually identical but adds a second sentinel convention next to Mock 1's `status`.
3. **Two technique tiers (`Complete`, `Rapprox`).** Needed because the `rapproximate` error
   test requires completion to succeed and return a recipe without `rapproximate!`, while the
   interface test requires one with it. Both are kept rather than parameterizing a single
   type.

## Status checklist

- [x] Plan and decisions approved (2026-12-01)
- [ ] Increment 1: inert tier + docs wiring + `adjoint`, `dimchecks`, `error_types`
  - [ ] stub + migration outline approved (written, awaiting approval)
  - [ ] migrations approved (written; full suite passed 3250/3250, awaiting approval)
- [ ] Increment 2: `Mul5` tier + split `multiplication`
  - [ ] stub + migration outline approved
  - [ ] migrations approved
- [ ] Increment 3: `Complete`, `Rapprox` tiers + `types`, `rapproximate_interface`
  - [ ] stub + migration outline approved
  - [ ] migrations approved (full suite)
- [ ] Before PR: delete `docs/src/dev/` and the `Development` entry in `docs/make.jl`
