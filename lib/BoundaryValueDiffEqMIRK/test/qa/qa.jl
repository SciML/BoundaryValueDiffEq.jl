using SciMLTesting
using BoundaryValueDiffEqMIRK
using Test

include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "qa", "reexports.jl"))

run_qa(
    BoundaryValueDiffEqMIRK;
    ei_kwargs = (;
        # External internals with no public replacement:
        #   - StandardBVProblem: SciMLBase-owned problem type, not public.
        #   - pickchunksize: ForwardDiff internal.
        all_explicit_imports_are_public = (;
            ignore = (:StandardBVProblem, :pickchunksize),
        ),
        # SciMLStructures does not mark its interface public. SparseConnectivityTracer
        # exposes the pattern of a dual through its internal tracer accessor.
        all_qualified_accesses_are_public = (;
            ignore = (:Tunable, :canonicalize, :isscimlstructure, :tracer),
        ),
    ),
    reexports_allow = MIRK_REEXPORTS,
)

test_reexport_surface(BoundaryValueDiffEqMIRK, MIRK_REEXPORTS, @__MODULE__)
