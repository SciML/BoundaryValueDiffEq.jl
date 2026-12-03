using SciMLTesting
using BoundaryValueDiffEq
using SciMLBase
using JET
using Test

# Load the weak dependencies so ExplicitImports analyzes both extensions.
using BVPInterface
using ODEInterface

@test Base.get_extension(BoundaryValueDiffEq, :BoundaryValueDiffEqBVPInterfaceExt) !== nothing

include("reexports.jl")

run_qa(
    BoundaryValueDiffEq;
    aqua_kwargs = (;
        piracies = (; treat_as_own = [SciMLBase.BVProblem]),
    ),
    reexports_allow = ROOT_REEXPORTS,
    ei_kwargs = (;
        all_qualified_accesses_are_public = (;
            ignore = (
                # ForwardDiff declares no `public` names at all (it exports only
                # `DiffResults`), including for these documented in-place AD calls.
                :gradient!,
                :jacobian!,
            ),
        ),
        all_explicit_imports_are_public = (;
            ignore = (
                # ODEInterface and BVPInterface have no `export` statements or `public`
                # declarations. Their documented API includes solver
                # entry points, option keys, and solution accessors that
                # ExplicitImports treats as non-public.
                :Bvpm2,
                :OPT_ADDGRIDPOINTS,
                :OPT_BVPCLASS,
                :OPT_COLLOCATIONPTS,
                :OPT_DIAGNOSTICOUTPUT,
                :OPT_ERRORCONTROL,
                :OPT_MAXSTEPS,
                :OPT_MAXSUBINTERVALS,
                :OPT_METHODCHOICE,
                :OPT_RHS_CALLMODE,
                :OPT_RTOL,
                :OPT_SINGULARTERM,
                :OPT_SUBINTERVALS,
                :OPT_SOLMETHOD,
                :OptionsODE,
                :RHS_CALL_INSITU,
                :bvpm2_destroy,
                :bvpm2_get_x,
                :bvpm2_init,
                :bvpm2_solve,
                :bvpsol,
                :colnew,
                :colsys,
                :evalSolution,
                :getSolutionGrid,
            ),
        ),
    ),
)

test_reexport_surface(BoundaryValueDiffEq, ROOT_REEXPORTS, @__MODULE__)
