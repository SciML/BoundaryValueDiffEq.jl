module BoundaryValueDiffEqBVPInterfaceExt

using BoundaryValueDiffEq: COLSYS
using BoundaryValueDiffEqCore: __extract_u0, __initial_guess_length, __extract_mesh,
    __flatten_initial_guess, __get_bcresid_prototype, __initial_guess, _process_verbose_param
using BVPInterface: OptionsODE, OPT_BVPCLASS, OPT_COLLOCATIONPTS,
    OPT_DIAGNOSTICOUTPUT, OPT_MAXSUBINTERVALS, OPT_RTOL, OPT_ADDGRIDPOINTS,
    colsys, evalSolution
using ForwardDiff: ForwardDiff
using SciMLBase: SciMLBase, BVProblem, TwoPointBVProblem, ReturnCode, LinearInterpolation
using SciMLLogging: @SciMLMessage

function SciMLBase.__solve(
        prob::BVProblem, alg::COLSYS; maxiters = nothing,
        reltol = 1.0e-3, dt = 0.0, verbose = true, kwargs...
    )
    maxiters === nothing || throw(ArgumentError("COLSYS does not support `maxiters`."))

    verbose_spec = _process_verbose_param(verbose)
    t₀, t₁ = prob.tspan
    n = __initial_guess_length(prob.u0)
    n == 0 && throw(ArgumentError("COLSYS requires at least one initial guess sample."))
    u0 = __extract_u0(prob.u0, prob.p, t₀)

    if n > 1
        sample_times = __extract_mesh(prob.u0, t₀, t₁, n - 1)
        all(>(0), diff(sample_times)) ||
            throw(ArgumentError("COLSYS initial guess times must be strictly increasing."))
        samples = eachcol(__flatten_initial_guess(prob.u0))
        interpolation = LinearInterpolation(sample_times, samples)
        guess_state = t -> interpolation(
            clamp(t, first(sample_times), last(sample_times)), nothing, Val{0}, prob.p
        )
        mesh = [t₀; filter(t -> t₀ < t < t₁, sample_times); t₁]
    elseif n == 1
        guess_state = _ -> u0
        mesh = [t₀, t₁]
    else
        dt > 0 || throw(ArgumentError("`dt` must be positive when the initial guess supplies no mesh."))
        mesh = __extract_mesh(prob.u0, t₀, t₁, float(dt))
        guess_state = prob.u0 isa Function ? (t -> __initial_guess(prob.u0, prob.p, t)) : (_ -> u0)
    end

    orders = ones(Int, length(u0))
    iip = SciMLBase.isinplace(prob)

    rhs = (t, u, du) -> begin
        if iip
            prob.f(du, u, prob.p, t)
        else
            du .= prob.f(u, prob.p, t)
        end
        return nothing
    end

    jac = prob.f.jac
    Drhs = if jac === nothing
        (t, u, df) -> ForwardDiff.jacobian!(df, (du, state) -> rhs(t, state, du), similar(u), u)
    elseif iip
        (t, u, df) -> jac(df, u, prob.p, t)
    else
        (t, u, df) -> (df .= jac(u, prob.p, t))
    end

    if prob.problem_type isa TwoPointBVProblem
        bcresid_prototype, _ = __get_bcresid_prototype(prob.problem_type, prob, u0)
        n_bc_a = length(first(bcresid_prototype))
        n_bc_b = length(last(bcresid_prototype))
        zeta = vcat(fill(t₀, n_bc_a), fill(t₁, n_bc_b))
        boundary_residual = (i, z) -> begin
            endpoint, component = i <= n_bc_a ? (1, i) : (2, i - n_bc_a)
            endpoint_bc = prob.f.bc[endpoint]
            resid = if iip
                buffer = similar(bcresid_prototype[endpoint], eltype(z))
                endpoint_bc(buffer, z, prob.p)
                buffer
            else
                endpoint_bc(z, prob.p)
            end
            return resid[component]
        end
        bc = (i, z, resid) -> begin
            resid[1] = boundary_residual(i, z)
            return nothing
        end
        Dbc = (i, z, dbc) -> begin
            ForwardDiff.gradient!(dbc, state -> boundary_residual(i, state), z)
            return nothing
        end
        fixed_points = typeof(t₀)[]
    else
        (alg.zeta !== nothing && alg.bc_func !== nothing && alg.dbc_func !== nothing) ||
            throw(ArgumentError("Multipoint COLSYS problems require `zeta`, `bc_func`, and `dbc_func`."))
        zeta = collect(alg.zeta)
        issorted(zeta) || throw(ArgumentError("COLSYS requires `zeta` in ascending order."))
        bc = alg.bc_func
        Dbc = alg.dbc_func
        fixed_points = filter(t -> t₀ < t < t₁, zeta)
    end

    opt = OptionsODE(
        OPT_BVPCLASS => alg.bvpclass, OPT_COLLOCATIONPTS => alg.collocationpts,
        OPT_DIAGNOSTICOUTPUT => alg.diagnostic_output, OPT_MAXSUBINTERVALS => alg.max_num_subintervals,
        OPT_RTOL => reltol, OPT_ADDGRIDPOINTS => fixed_points
    )

    guess = (t, u, du) -> begin
        u .= guess_state(t)
        rhs(t, u, du)
        return nothing
    end

    sol, retcode, stats = colsys([t₀, t₁], orders, zeta, rhs, Drhs, bc, Dbc, guess, opt)

    if retcode == 0
        @SciMLMessage(
            "COLSYS: Collocation matrix is singular (retcode=0)",
            verbose_spec, :colnew_matrix
        )
    elseif retcode == -1
        @SciMLMessage(
            "COLSYS: The expected no. of subintervals exceeds storage (try to increase `OPT_MAXSUBINTERVALS`) (retcode=-1)",
            verbose_spec, :colnew_resources
        )
    elseif retcode == -2
        @SciMLMessage(
            "COLSYS: The nonlinear iteration has not converged (retcode=-2)",
            verbose_spec, :colnew_convergence
        )
    elseif retcode == -3
        @SciMLMessage(
            "COLSYS: There is an input data error (retcode=-3)",
            verbose_spec, :colnew_input
        )
    end

    evalsol = evalSolution(sol, mesh)
    destats = SciMLBase.DEStats(
        stats["no_rhs_calls"], 0, 0, 0, stats["no_jac_calls"], 0, 0, 0, 0, 0, 0, 0, 0
    )

    return SciMLBase.build_solution(
        prob, alg, mesh, collect(Vector{eltype(evalsol)}, eachrow(evalsol));
        retcode = retcode > 0 ? ReturnCode.Success : ReturnCode.Failure,
        stats = destats, original = (sol, retcode, stats)
    )
end

end
