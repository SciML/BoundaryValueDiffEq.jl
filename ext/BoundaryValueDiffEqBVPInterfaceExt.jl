module BoundaryValueDiffEqBVPInterfaceExt

using BoundaryValueDiffEq: COLSYS
using BoundaryValueDiffEqCore: __extract_u0, __initial_guess_length, __extract_mesh,
    __flatten_initial_guess, __get_bcresid_prototype, __initial_guess, _process_verbose_param
using BVPInterface: OptionsODE, OPT_BVPCLASS, OPT_COLLOCATIONPTS, OPT_MAXSTEPS,
    OPT_DIAGNOSTICOUTPUT, OPT_MAXSUBINTERVALS, OPT_RTOL, OPT_ADDGRIDPOINTS,
    colsys, evalSolution
using FastClosures: @closure
using ForwardDiff: ForwardDiff
using SciMLBase: SciMLBase, BVProblem, TwoPointBVProblem, ReturnCode
using SciMLLogging: @SciMLMessage

function SciMLBase.__solve(
        prob::BVProblem, alg::COLSYS; maxiters = 1000,
        reltol = 1.0e-3, dt = 0.0, verbose = true, kwargs...
    )
    dt ≤ 0 && throw(ArgumentError("`dt` must be positive"))

    verbose_spec = _process_verbose_param(verbose)

    t₀, t₁ = prob.tspan
    u0_ = __extract_u0(prob.u0, prob.p, t₀)
    n = __initial_guess_length(prob.u0)

    u0 = __flatten_initial_guess(prob.u0)
    mesh = __extract_mesh(prob.u0, t₀, t₁, ifelse(n == -1, dt, n - 1))
    if u0 === nothing
        # initial_guess function was provided
        u0 = mapreduce(@closure(t -> vec(__initial_guess(prob.u0, prob.p, t))), hcat, mesh)
    end

    no_odes = length(u0_)

    orders = ones(Int, no_odes)
    _tspan = [prob.tspan[1], prob.tspan[2]]
    iip = SciMLBase.isinplace(prob)

    rhs = @closure (t, u, du) -> begin
        if iip
            prob.f(du, u, prob.p, t)
        else
            (du .= prob.f(u, prob.p, t))
        end
    end

    if prob.f.jac === nothing
        if iip
            jac = (df, u, p, t) -> begin
                _du = similar(u)
                prob.f(_du, u, p, t)
                _f = @closure (du, u) -> prob.f(du, u, p, t)
                ForwardDiff.jacobian!(df, _f, _du, u)
                return
            end
        else
            jac = (df, u, p, t) -> begin
                _du = prob.f(u, p, t)
                _f = @closure (du, u) -> (du .= prob.f(u, p, t))
                ForwardDiff.jacobian!(df, _f, _du, u)
                return
            end
        end
    else
        jac = prob.f.jac
    end
    Drhs = @closure (t, u, df) -> jac(df, u, prob.p, t)

    bcresid_prototype, _ = __get_bcresid_prototype(prob.problem_type, prob, u0)

    if prob.problem_type isa TwoPointBVProblem
        n_bc_a = length(first(bcresid_prototype))
        n_bc_b = length(last(bcresid_prototype))
        zeta = vcat(fill(first(prob.tspan), n_bc_a), fill(last(prob.tspan), n_bc_b))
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
        fixed_points = nothing
    else
        zeta = sort(alg.zeta)
        bc = alg.bc_func
        Dbc = alg.dbc_func
        left_index = findlast(x -> x ≈ t₀, zeta) + 1
        right_index = findfirst(x -> x ≈ t₁, zeta) - 1
        fixed_points = alg.zeta[left_index:right_index]
    end

    if fixed_points === nothing
        opt = OptionsODE(
            OPT_BVPCLASS => alg.bvpclass, OPT_COLLOCATIONPTS => alg.collocationpts,
            OPT_MAXSTEPS => maxiters, OPT_DIAGNOSTICOUTPUT => alg.diagnostic_output,
            OPT_MAXSUBINTERVALS => alg.max_num_subintervals, OPT_RTOL => reltol
        )
    else
        opt = OptionsODE(
            OPT_BVPCLASS => alg.bvpclass, OPT_COLLOCATIONPTS => alg.collocationpts,
            OPT_MAXSTEPS => maxiters, OPT_DIAGNOSTICOUTPUT => alg.diagnostic_output,
            OPT_MAXSUBINTERVALS => alg.max_num_subintervals,
            OPT_RTOL => reltol, OPT_ADDGRIDPOINTS => fixed_points
        )
    end

    # Provide initial guess could really help COLSYS to converge
    guess = @closure (t, u, du) -> begin
        if iip
            u .= prob.u0
            prob.f(du, u, prob.p, t)
        else
            u .= prob.u0
            (du .= prob.f(u, prob.p, t))
        end
    end

    sol, retcode, stats = colsys(_tspan, orders, zeta, rhs, Drhs, bc, Dbc, guess, opt)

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
