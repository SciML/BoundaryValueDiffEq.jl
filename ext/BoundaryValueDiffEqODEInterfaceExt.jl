module BoundaryValueDiffEqODEInterfaceExt

using BoundaryValueDiffEq: BVPM2, BVPSOL, COLNEW
using BoundaryValueDiffEqCore: __extract_u0, __initial_guess_length, __extract_mesh,
    __flatten_initial_guess, __get_bcresid_prototype,
    __has_initial_guess, __initial_guess, __guess_bracket, _process_verbose_param
using SciMLBase: SciMLBase, BVProblem, TwoPointBVProblem, ReturnCode
using SciMLLogging: @SciMLMessage
using ODEInterface: OptionsODE, OPT_RTOL, OPT_METHODCHOICE, OPT_DIAGNOSTICOUTPUT,
    OPT_ERRORCONTROL, OPT_SINGULARTERM, OPT_MAXSTEPS, OPT_BVPCLASS,
    OPT_SOLMETHOD, OPT_RHS_CALLMODE, OPT_COLLOCATIONPTS, OPT_ADDGRIDPOINTS,
    OPT_MAXSUBINTERVALS, RHS_CALL_INSITU, evalSolution
using ODEInterface: Bvpm2, bvpm2_init, bvpm2_solve, bvpm2_destroy, bvpm2_get_x
using ODEInterface: bvpsol
using ODEInterface: colnew

using FastClosures: @closure
using ForwardDiff: ForwardDiff

#------
# BVPM2
#------
function SciMLBase.__solve(prob::BVProblem, alg::BVPM2; dt = 0.0, reltol = 1.0e-3, kwargs...)
    if !(prob.problem_type isa TwoPointBVProblem)
        throw(ArgumentError("`BVPM2` only supports `TwoPointBVProblem!`"))
    end

    t₀, t₁ = prob.tspan
    u0_ = __extract_u0(prob.u0, prob.p, t₀)
    u0_size = size(u0_)
    n = __initial_guess_length(prob.u0)

    n == -1 && dt ≤ 0 && throw(ArgumentError("`dt` must be positive."))

    mesh = __extract_mesh(prob.u0, t₀, t₁, ifelse(n == -1, dt, n - 1))
    n = length(mesh) - 1
    no_odes = length(u0_)

    if prob.f.bcresid_prototype !== nothing
        left_bc, right_bc = prob.f.bcresid_prototype.x
        left_bc_size, right_bc_size = size(left_bc), size(right_bc)
        no_left_bc = length(left_bc)
    else
        left_bc = prob.f.bc[1](u0_, prob.p) # Guaranteed to be out of place here
        no_left_bc = length(left_bc)
    end

    obj = Bvpm2()
    if prob.u0 isa Function
        guess_function = @closure (x, y) -> (y .= vec(__initial_guess(prob.u0, prob.p, x)))
        bvpm2_init(
            obj, no_odes, no_left_bc, mesh, guess_function,
            eltype(u0_)[], alg.max_num_subintervals
        )
    else
        u0 = __flatten_initial_guess(prob.u0)
        bvpm2_init(
            obj, no_odes, no_left_bc, mesh, u0, eltype(u0)[], alg.max_num_subintervals
        )
    end

    bvp2m_f = if SciMLBase.isinplace(prob)
        @closure (t, u, du) -> prob.f(reshape(du, u0_size), reshape(u, u0_size), prob.p, t)
    else
        @closure (t, u, du) -> du .= vec(prob.f(reshape(u, u0_size), prob.p, t))
    end
    bvp2m_bc = if SciMLBase.isinplace(prob)
        @closure (
            ya,
            yb,
            bca,
            bcb,
        ) -> begin
            prob.f.bc[1](reshape(bca, left_bc_size), reshape(ya, u0_size), prob.p)
            prob.f.bc[2](reshape(bcb, right_bc_size), reshape(yb, u0_size), prob.p)
            return nothing
        end
    else
        @closure (
            ya, yb, bca, bcb,
        ) -> begin
            bca .= vec(prob.f.bc[1](reshape(ya, u0_size), prob.p))
            bcb .= vec(prob.f.bc[2](reshape(yb, u0_size), prob.p))
            return nothing
        end
    end

    opt = OptionsODE(
        OPT_RTOL => reltol, OPT_METHODCHOICE => alg.method_choice,
        OPT_DIAGNOSTICOUTPUT => alg.diagnostic_output,
        OPT_SINGULARTERM => alg.singular_term, OPT_ERRORCONTROL => alg.error_control
    )

    sol, retcode, stats = bvpm2_solve(obj, bvp2m_f, bvp2m_bc, opt)
    retcode = retcode ≥ 0 ? ReturnCode.Success : ReturnCode.Failure
    destats = SciMLBase.DEStats(
        stats["no_rhs_calls"], 0, 0, 0, stats["no_jac_calls"], 0, 0, 0, 0, 0, 0, 0, 0
    )

    x_mesh = bvpm2_get_x(sol)
    evalsol = evalSolution(sol, x_mesh)
    ivpsol = SciMLBase.build_solution(
        prob, alg, x_mesh,
        map(x -> reshape(convert(Vector{eltype(evalsol)}, x), u0_size), eachcol(evalsol));
        retcode, stats = destats, original = (sol, retcode, stats)
    )

    bvpm2_destroy(obj)
    bvpm2_destroy(sol)

    return ivpsol
end

#-------
# BVPSOL
#-------
function SciMLBase.__solve(
        prob::BVProblem, alg::BVPSOL; maxiters = 1000,
        reltol = 1.0e-3, dt = 0.0, verbose = true, kwargs...
    )
    if !(prob.problem_type isa TwoPointBVProblem)
        throw(ArgumentError("`BVPSOL` only supports `TwoPointBVProblem!`"))
    end
    if !__has_initial_guess(prob.u0)
        throw(ArgumentError("Initial Guess is required for `BVPSOL`"))
    end

    verbose_spec = _process_verbose_param(verbose)

    t₀, t₁ = prob.tspan
    u0_ = __extract_u0(prob.u0, prob.p, t₀)
    u0_size = size(u0_)
    n = __initial_guess_length(prob.u0)

    n == -1 && dt ≤ 0 && throw(ArgumentError("`dt` must be positive."))
    u0 = __flatten_initial_guess(prob.u0)
    mesh = __extract_mesh(prob.u0, t₀, t₁, ifelse(n == -1, dt, n - 1))
    if u0 === nothing
        # initial_guess function was provided
        u0 = mapreduce(@closure(t -> vec(__initial_guess(prob.u0, prob.p, t))), hcat, mesh)
    end

    if prob.f.bcresid_prototype !== nothing
        left_bc, right_bc = prob.f.bcresid_prototype.x
        left_bc_size, right_bc_size = size(left_bc), size(right_bc)
        no_left_bc = length(left_bc)
    else
        left_bc = prob.f.bc[1](u0_, prob.p) # Guaranteed to be out of place here
        no_left_bc = length(left_bc)
    end

    opt = OptionsODE(
        OPT_RTOL => reltol, OPT_MAXSTEPS => maxiters, OPT_BVPCLASS => alg.bvpclass,
        OPT_SOLMETHOD => alg.sol_method, OPT_RHS_CALLMODE => RHS_CALL_INSITU
    )

    bvpsol_f = if SciMLBase.isinplace(prob)
        @closure (t, u, du) -> prob.f(reshape(du, u0_size), reshape(u, u0_size), prob.p, t)
    else
        @closure (t, u, du) -> du .= vec(prob.f(reshape(u, u0_size), prob.p, t))
    end

    bvpsol_bc = if SciMLBase.isinplace(prob)
        @closure (
            ya, yb,
            r,
        ) -> begin
            left_bc = reshape(@view(r[1:no_left_bc]), left_bc_size)
            right_bc = reshape(@view(r[(no_left_bc + 1):end]), right_bc_size)
            prob.f.bc[1](left_bc, reshape(ya, u0_size), prob.p)
            prob.f.bc[2](right_bc, reshape(yb, u0_size), prob.p)
            return nothing
        end
    else
        @closure (
            ya,
            yb,
            r,
        ) -> begin
            r[1:no_left_bc] .= vec(prob.f.bc[1](reshape(ya, u0_size), prob.p))
            r[(no_left_bc + 1):end] .= vec(prob.f.bc[2](reshape(yb, u0_size), prob.p))
            return nothing
        end
    end

    sol_t, sol_x, retcode, stats = bvpsol(bvpsol_f, bvpsol_bc, mesh, u0, alg.odesolver, opt)

    if retcode == -3
        @SciMLMessage(
            "BVPSOL: Integrator failed to complete the trajectory (retcode=-3)",
            verbose_spec,
            :bvpsol_integrator
        )
    elseif retcode == -4
        @SciMLMessage(
            "BVPSOL: Gauss Newton method failed to converge (retcode=-4)",
            verbose_spec,
            :bvpsol_convergence
        )
    elseif retcode == -5
        @SciMLMessage(
            "BVPSOL: Given initial values inconsistent with separable linear bc (retcode=-5)",
            verbose_spec,
            :bvpsol_bc_inconsistent
        )
    elseif retcode == -6
        @SciMLMessage(
            "BVPSOL: Iterative refinement failed to converge for `sol_method=0`. Termination since multiple shooting condition or condition of Jacobian is too bad for `sol_method=1` (retcode=-6)",
            verbose_spec,
            :bvpsol_convergence
        )
    elseif retcode == -8
        @SciMLMessage(
            "BVPSOL: Condensing algorithm for linear block system fails, try `sol_method=1` (retcode=-8)",
            verbose_spec,
            :bvpsol_linear_solver
        )
    elseif retcode == -9
        @SciMLMessage(
            "BVPSOL: Sparse linear solver failed (retcode=-9)",
            verbose_spec,
            :bvpsol_linear_solver
        )
    elseif retcode == -10
        @SciMLMessage(
            "BVPSOL: Real or integer work-space exhausted (retcode=-10)",
            verbose_spec,
            :bvpsol_resources
        )
    elseif retcode == -11
        @SciMLMessage(
            "BVPSOL: Rank reduction failed - resulting rank is zero (retcode=-11)",
            verbose_spec,
            :bvpsol_linear_solver
        )
    end

    # Determine the return code for SciMLBase
    # For retcode -5 (initial values inconsistent with separable linear bc),
    # the solver may still produce a valid solution. Check the BC residuals
    # to determine if the solution is acceptable.
    sciml_retcode = if retcode ≥ 0
        ReturnCode.Success
    elseif retcode == -5
        # Check if the solution satisfies the boundary conditions within tolerance
        ya = sol_x[:, 1]
        yb = sol_x[:, end]
        bc_resid = zeros(eltype(sol_x), length(ya))
        bvpsol_bc(ya, yb, bc_resid)
        # Use the same tolerance as the solver
        if maximum(abs, bc_resid) ≤ reltol
            ReturnCode.Success
        else
            ReturnCode.Failure
        end
    else
        ReturnCode.Failure
    end

    ivpsol = SciMLBase.build_solution(
        prob, alg, sol_t,
        map(x -> reshape(convert(Vector{eltype(u0_)}, x), u0_size), eachcol(sol_x));
        retcode = sciml_retcode, stats, original = (sol_t, sol_x, retcode, stats)
    )

    return ivpsol
end

#-------
# COLNEW
#-------
function colnew_perturbed_residual(f, i, z)
    try
        return f(i, z)
    catch err
        err isa DomainError || rethrow()
        return NaN
    end
end

function colnew_boundary_workspace(residual!, z, n)
    values = similar(z, n)
    jacobian = similar(z, n, length(z))
    active_row = Ref(1)
    valid = Ref(true)
    evaluate! = (out, x) -> begin
        if valid[]
            try
                residual!(out, x)
            catch err
                # The native call succeeded. Dispatch and type mismatches here
                # can come from callbacks that only accept real inputs.
                err isa Union{MethodError, TypeError} || rethrow()
                valid[] = false
                fill!(out, zero(eltype(out)))
            end
            valid[] = valid[] && isfinite(out[active_row[]])
        end
        return nothing
    end
    config = ForwardDiff.JacobianConfig(evaluate!, values, z)
    return (; values, jacobian, active_row, valid, evaluate!, config, trial = similar(z))
end

function colnew_boundary_row!(row, f, z, linear, work, i)
    value = f(i, z)
    isfinite(value) || throw(DomainError(value, "COLNEW boundary residual must be finite"))
    if value isa eltype(z)
        work.active_row[] = i
        work.valid[] = true
        ForwardDiff.jacobian!(work.jacobian, work.evaluate!, work.values, z, work.config)
        @views derivatives = work.jacobian[i, :]
        if work.valid[] && all(isfinite, derivatives)
            row .= derivatives
            return nothing
        end
    end

    trial = work.trial
    copyto!(trial, z)
    precision = max(eps(float(one(value))), eps(eltype(z)))
    relative_step = cbrt(precision)
    for j in eachindex(z)
        zj = z[j]
        isfinite(zj) || throw(DomainError(zj, "COLNEW boundary state must be finite"))
        scale = max(one(zj), abs(zj))
        # An affine residual permits a large step to resolve a large offset.
        step = linear ? max(scale, abs(value)) : relative_step * scale
        slope = oftype(zj, NaN)
        while step >= precision * scale
            plus, minus = zj + step, zj - step
            trial[j] = plus
            upper = isfinite(plus) ? colnew_perturbed_residual(f, i, trial) : NaN
            trial[j] = minus
            lower = isfinite(minus) ? colnew_perturbed_residual(f, i, trial) : NaN
            if isfinite(upper) && isfinite(lower)
                slope = (upper - lower) / (plus - minus)
                break
            elseif isfinite(upper)
                isfinite(slope) || (slope = (upper - value) / (plus - zj))
            elseif isfinite(lower)
                isfinite(slope) || (slope = (value - lower) / (zj - minus))
            end
            step /= 2
        end
        isfinite(slope) || throw(DomainError(zj, "COLNEW could not differentiate the boundary residual"))
        row[j] = slope
        trial[j] = zj
    end
    return nothing
end

function colnew_boundary_callbacks(callback, p, prototype, ::Type{T}, z, iip, linear) where {T}
    if iip
        buffer = zeros(T, length(prototype))
        if !applicable(callback, buffer, z, p) && T !== eltype(prototype)
            buffer = zeros(eltype(prototype), length(prototype))
        end
        return colnew_inplace_boundary_callbacks(callback, p, buffer, z, linear)
    end
    residual = (i, x) -> callback(x, p)[i]
    residual! = (out, x) -> (out .= callback(x, p))
    return colnew_boundary_callbacks(residual, residual!, z, length(prototype), linear)
end

function colnew_inplace_boundary_callbacks(callback, p, buffer, z, linear)
    residual! = (out, x) -> begin
        fill!(out, zero(eltype(out)))
        return callback(out, x, p)
    end
    residual = (i, x) -> begin
        residual!(buffer, x)
        return buffer[i]
    end
    return colnew_boundary_callbacks(residual, residual!, z, length(buffer), linear)
end

function colnew_boundary_callbacks(residual, residual!, z, n, linear)
    work = colnew_boundary_workspace(residual!, z, n)
    derivative! = (i, x, row) -> colnew_boundary_row!(row, residual, x, linear, work, i)
    return residual, derivative!
end

function SciMLBase.__solve(
        prob::BVProblem, alg::COLNEW; maxiters = 1000,
        reltol = 1.0e-3, dt = 0.0, verbose = true, kwargs...
    )
    dt ≤ 0 && throw(ArgumentError("`dt` must be positive"))

    verbose_spec = _process_verbose_param(verbose)

    t₀, t₁ = prob.tspan
    u0_ = __extract_u0(prob.u0, prob.p, t₀)
    n = __initial_guess_length(prob.u0)
    mesh = __extract_mesh(prob.u0, t₀, t₁, ifelse(n == -1, dt, n - 1))
    no_odes = length(u0_)
    orders = ones(Int, no_odes)
    _tspan = Float64[t₀, t₁]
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
    elseif iip
        jac = prob.f.jac
    else
        jac = @closure (df, u, p, t) -> (df .= prob.f.jac(u, p, t))
    end
    Drhs = @closure (t, u, df) -> jac(df, u, prob.p, t)

    twopoint = prob.problem_type isa TwoPointBVProblem
    linear = alg.bvpclass == 0
    if twopoint
        samples = __flatten_initial_guess(prob.u0)
        T = if samples === nothing && iip
            # Match the element type of the original concatenated functional guess.
            mapreduce(
                t -> eltype(__initial_guess(prob.u0, prob.p, t)), promote_type,
                Iterators.drop(mesh, 1); init = eltype(u0_)
            )
        else
            eltype(samples === nothing ? u0_ : samples)
        end
        bcresid_prototype, _ = __get_bcresid_prototype(prob.problem_type, prob, u0_)
        n_bc_a, n_bc_b = length.(bcresid_prototype)
        zeta = vcat(fill(t₀, n_bc_a), fill(t₁, n_bc_b))
        # ODEInterface supplies Vector{Float64} states to both callbacks.
        native_state = zeros(Float64, no_odes)
        left_bc, left_derivative! = colnew_boundary_callbacks(
            prob.f.bc[1], prob.p, bcresid_prototype[1], T, native_state, iip, linear
        )
        right_bc, right_derivative! = colnew_boundary_callbacks(
            prob.f.bc[2], prob.p, bcresid_prototype[2], T, native_state, iip, linear
        )
        condition = (i, z) -> i <= n_bc_a ? left_bc(i, z) : right_bc(i - n_bc_a, z)
        bc = (i, z, r) -> (r[1] = condition(i, z))
        Dbc = (i, z, row) -> begin
            return i <= n_bc_a ? left_derivative!(i, z, row) : right_derivative!(i - n_bc_a, z, row)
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

    guess = if !linear && twopoint
        values! = if samples === nothing
            @closure (t, z) -> (z .= vec(__initial_guess(prob.u0, prob.p, t)))
        elseif n > 1
            @closure (t, z) -> begin
                i, fraction = __guess_bracket(mesh, t)
                iszero(fraction) && return @views z .= samples[:, i]
                @views z .= (1 - fraction) .* samples[:, i] .+ fraction .* samples[:, i + 1]
            end
        else
            @closure (t, z) -> (z .= vec(u0_))
        end
        @closure (t, z, dmx) -> begin
            values!(t, z)
            # Native boundary rows use only the state. Collocation points
            # are interior and need the first-order derivative guess.
            if t == first(_tspan) || t == last(_tspan)
                fill!(dmx, 0)
            else
                rhs(t, z, dmx)
            end
            return nothing
        end
    else
        nothing
    end
    sol, retcode, stats = colnew(_tspan, orders, zeta, rhs, Drhs, bc, Dbc, guess, opt)

    if retcode == 0
        @SciMLMessage(
            "COLNEW: Collocation matrix is singular (retcode=0)",
            verbose_spec,
            :colnew_matrix
        )
    elseif retcode == -1
        @SciMLMessage(
            "COLNEW: The expected no. of subintervals exceeds storage (try to increase `OPT_MAXSUBINTERVALS`) (retcode=-1)",
            verbose_spec,
            :colnew_resources
        )
    elseif retcode == -2
        @SciMLMessage(
            "COLNEW: The nonlinear iteration has not converged (retcode=-2)",
            verbose_spec,
            :colnew_convergence
        )
    elseif retcode == -3
        @SciMLMessage(
            "COLNEW: There is an input data error (retcode=-3)",
            verbose_spec,
            :colnew_input
        )
    end

    successful = retcode > 0
    if successful && linear && twopoint
        # Component tolerances control the state error, while boundary rows may couple components.
        if reltol isa Number
            boundary_reltol = reltol
        else
            boundary_reltol = minimum(Iterators.filter(!isnan, convert(Vector{Float64}, reltol)))
        end
        left, right = evalSolution(sol, t₀), evalSolution(sol, t₁)
        origin = zero(left)
        row = similar(left)
        successful = all(eachindex(zeta)) do i
            state = i <= n_bc_a ? left : right
            value = condition(i, state)
            offset = condition(i, origin)
            isfinite(value) && isfinite(offset) || return false
            offset_scale = max(1, abs(offset))
            precision = max(eps(eltype(state)), eps(float(one(value))))
            abs(value) <= max(boundary_reltol, precision) * offset_scale && return true
            Dbc(i, state, row)
            state_scale = sum(j -> abs(row[j]) * max(abs(left[j]), abs(right[j])), eachindex(row))
            return isfinite(state_scale) && abs(value) <= precision * state_scale
        end
    end
    evalsol = evalSolution(sol, mesh)
    destats = SciMLBase.DEStats(
        stats["no_rhs_calls"], 0, 0, 0, stats["no_jac_calls"], 0, 0, 0, 0, 0, 0, 0, 0
    )

    return SciMLBase.build_solution(
        prob, alg, mesh, collect(Vector{eltype(evalsol)}, eachrow(evalsol));
        retcode = successful ? ReturnCode.Success : ReturnCode.Failure,
        stats = destats, original = (sol, retcode, stats)
    )
end

export BVPM2, BVPSOL, COLNEW

end
