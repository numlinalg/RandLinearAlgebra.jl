# Test Mock Consolidation: Overview

## Goal

Replace the per-file `Test*` stub types in `test/` with shared `Mock*` types, one mock
family at a time, without changing what any test checks.

## Current status

- **State:** Mock 1 is done and merged into `main` in PR #197 (2026-11-24). The detailed plan
  for Mock 2 is approved (2026-12-01); all three increments are committed on
  `vp/test-mocks-approximator`; the PR is not yet open. Mocks 3-8 are not started. `vp/test-mocks` has
  been brought up to `main`, and these plan docs and the `Development` entry in
  `docs/make.jl` were restored on it afterwards; they are not on `main`.
- **Next step:** Mock 2 before-PR cleanup and PR, then the detailed plan for Mock 3 (check
  PR #185 first).
- **Last updated:** 2026-12-01

Update this section, and the one in the active mock's file, at every gate.

## Design (applies to every mock)

- **Location:** `test/test_helpers/mocks/mock_<family>.jl`. Each file defines one module (e.g.
  `MockCompressors`) that exports `Mock*` names and imports whatever it extends
  (`LinearAlgebra.mul!`, `RandLinearAlgebra` interface functions).
- **Loading:** `preamble.jl` `include`s every mock file, as it does `FieldTest` and
  `ApproxTol`. Each test module therefore gets its own copy, so methods defined for a mock
  never leak between test files. A test opts in with `using .MockCompressors`.
- **Tiers:** a family offers types by behavior. The **inert** tier has fields only and no
  methods, so abstract fallbacks throw `ArgumentError`. **Working** tiers define just enough
  interface to test one layer (e.g. `mul!`). A test uses the lowest tier that exercises what
  it checks. A file is split rather than extending a mock mid-file; a file may use several
  tiers that are already defined in the mock.
- **Naming:** `Mock<Thing>` for the inert tier, `Mock<Tier><Thing>` for working tiers. A
  `Test*` type stays local only where its shape is unique to one file (decided per mock).
- **Gates:** mock definitions are their own implementation, so the stub gate covers the mock
  definitions with docstrings plus a per-file migration outline, and the implement gate
  applies the migrations. No test logic changes. The plan is revised after every mock.
- **Docs:** each new mock module is included in `docs/make.jl`, added to `modules`, and
  documented in `docs/src/developer/test_mocks.md` (table row plus `@docs` block).
- **Plan files:** this overview holds the roadmap, overall status and the provisional notes
  for mocks that have no detailed plan yet. A mock's notes move into its own detailed file
  when that plan is written.

## Roadmap

Rows are in execution order.

| Item | Scope | Risk | Plan |
|:-----|:------|:-----|:-----|
| Mock 1 | `CompressorRecipe` with `n_rows`, `n_cols` (tiered) | Low | [Mock 1](mock1_compressors.md) (done) |
| Mock 2 | `Approximator` and `ApproximatorRecipe` (tiered) | Low | [Mock 2](mock2_approximators.md) (detailed, increments committed) |
| Mock 3 | Right-sketch compressor with `op` | Medium | Provisional, below |
| Mock 4 | Left-sketch compressor with `op` | Medium-high | Provisional, below |
| Mock 5 | `SolverError` and recipe | High | Provisional, below |
| Mock 6 | `Logger` and recipe | High | Provisional, below |
| Mock 7 | `SubSolver` and recipe | Medium | Provisional, below |
| Mock 8 | Remaining inert stubs | Low | Provisional, below (may be dropped) |

## Status checklist

- [x] Mock 1
- [ ] Mock 2 (all increments committed; PR pending)
- [ ] Mock 3
- [ ] Mock 4
- [ ] Mock 5
- [ ] Mock 6
- [ ] Mock 7
- [ ] Mock 8

## Provisional notes (Mocks 3-8)

Each mock gets a detailed plan, in its own file, once the previous mock is done. Expect
changes for Mocks 4-7 in particular.

### Mock 3: working right-sketch compressor

Adds `MockRightCompressor` and its recipe to `MockCompressors`. It has `cardinality`, `op`,
`complete_compressor(comp, A)` and a right `mul!`. `rangefinder.jl` and `randsvd.jl` hold
identical copies. `range_finder_helpers.jl` uses an immutable variant without `cardinality`
and a `TestRangeApproximatorRecipe <: RangeApproximatorRecipe` (not covered by Mock 2), so
its fit is uncertain. `rangefinder.jl` and `range_finder_helpers.jl` qualify the mock in
`mul!` signatures as `Main.<Module>.TestCompressorRecipe`, which disappears here.

### Mock 4: working left-sketch compressor

The `KTest`/`ITest` copies differ from Mock 3 by cardinality, the `(A, b)` signature of
`complete_compressor`, `update_compressor!` and a left `mul!`. Decide whether Mocks 3 and 4
share one parameterized type. The 900- and 500-line solver files assert on
`Main.KaczmarzTest.KTest*` names in `fieldtypes` checks, which must be rewritten.

### Mock 5: solver errors

`complete_error` is currently defined for `::Kaczmarz` in one copy and `::IHS` in the other.
Options are dispatching on `::Solver`, or per-solver extension methods kept in each test
file. The `NoRes` variants and the `col_projection` validation stubs are inert-like.

### Mock 6: loggers

The IHS logger adds `iteration`. The `col_projection` loggers (`I`, `II`, `III`) each omit a
different field to trigger a specific validation error, so they may become a tier ladder or
stay local.

### Mock 7: sub-solver

`KTestSubSolver` has `ldiv!`, `complete_sub_solver` and `update_sub_solver!`. The other
sub-solver stubs are inert. Moves with Mocks 5 and 6.

### Mock 8: remaining inert stubs

`*_abstract_types.jl` for Solver, SolverError, Logger, SubSolver, Selector, Distribution and
ApproximatorError, plus the `ErrorMethods` solver recipes. Migrate a stub only if the same
shape appears in two or more files. The `ErrorMethods` solver recipes differ by design and
will likely stay local. The `ApproximatorError` stubs appear only in
`approximator_error_abstract_types.jl` (Mock 2 migrates only its recipe), so they will likely
stay local. This mock may be dropped.

## Out of scope / potential issues

- Open PR #185 edits test files that Mocks 3-7 will also touch (`randsvd.jl`,
  `rangefinder.jl`, `kaczmarz.jl`, `ihs.jl`, `col_projection.jl`,
  `subsolver_abstract_types.jl`). Mocks 1 and 2 touch none of its files. Check its merge
  status before starting Mock 3.
- Before merging, remove the `Development` entry in `docs/make.jl` and these docs, as was
  done for `test-preamble`.

## Decisions log

- Mock modules are included from the preamble (user decision). This replaces the earlier
  idea of including each mock file from the individual test.
- Names use `Mock*` (user decision).
- Conflicting requirements are handled with tiers (inert vs working) and by splitting files,
  not by mutating a shared mock inside a file (user decision).
- Mock 1 includes `types` and `update`, which the first proposal had left out, because the
  tier design covers them naturally.
- Plans are written per mock, with Mocks 2-8 provisional (user decision).
- Plan docs are split: overview, one file per detailed mock, one file for the provisional
  mocks (user decision).
- Restoring missing `@test` assertions and fixing type instabilities are handled by an open
  PR, not by this plan (user decision).
- The provisional notes moved from `mocks_2_to_8.md` into this overview, which links to each
  detailed plan; `mocks_2_to_8.md` was deleted (user decision, 2026-12-01). Supersedes the
  previous entry's "one file for the provisional mocks".
- A file may use several predefined tiers without being split; the split rule only forbids
  extending a mock mid-file (user decision, Mock 2, 2026-12-01).
- Working tiers record that a method ran with `status::Bool`, not an integer `code` (user
  decision, Mock 2, 2026-12-01).
