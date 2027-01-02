using SciMLTesting
using BoundaryValueDiffEq
using SciMLBase
using JET
using Test

# ExplicitImports only analyzes an extension module once it has been materialized,
# which requires its trigger weakdep to be loaded. Without this, the QA checks
# silently skip BoundaryValueDiffEqODEInterfaceExt entirely.
using ODEInterface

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
                # `DiffResults`), so its documented in-place AD API has no
                # public spelling to switch to.
                :jacobian!,
                :JacobianConfig,
            ),
        ),
        all_explicit_imports_are_public = (;
            ignore = (
                # ODEInterface has no `export` statements and no `public`
                # declarations anywhere; its entire documented API -- solver
                # entry points, option keys, and solution accessors -- is
                # non-public by ExplicitImports' definition. There is no public
                # spelling for any of these names.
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
                :OPT_SOLMETHOD,
                :OptionsODE,
                :RHS_CALL_INSITU,
                :bvpm2_destroy,
                :bvpm2_get_x,
                :bvpm2_init,
                :bvpm2_solve,
                :bvpsol,
                :colnew,
                :evalSolution,
            ),
        ),
    ),
)

test_reexport_surface(BoundaryValueDiffEq, ROOT_REEXPORTS, @__MODULE__)

const ColnewExt = Base.get_extension(BoundaryValueDiffEq, :BoundaryValueDiffEqODEInterfaceExt)
function boundary!(r, x, p)
    r[1] = p[1] * x[1] * x[2] + p[2] * x[end]
    return nothing
end

@testset "COLNEW boundary workspace dispatch" begin
    state = [1.0, 4.0, 5.0]
    row = similar(state)
    _, derivative! = ColnewExt.colnew_boundary_callbacks(
        boundary!, [2.0, 3.0], zeros(1), Float64, state, true, false
    )
    JET.@test_opt target_modules = (ColnewExt,) derivative!(1, state, row)
    @test derivative!(1, state, row) === nothing
    @test row ≈ [8.0, 2.0, 3.0]
end
