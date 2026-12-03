# BVPInterface 0.1 loads its JLL with eval during initialization.
# Load this extension at runtime so that initialization runs outside precompilation.
__precompile__(false)

module BoundaryValueDiffEqBVPInterfaceExt

    using BoundaryValueDiffEq: COLSYS
    using BoundaryValueDiffEqCore: __extract_u0, __initial_guess_length, __extract_mesh,
        __flatten_initial_guess, __initial_guess, _process_verbose_param
    using BVPInterface: OptionsODE, OPT_BVPCLASS, OPT_COLLOCATIONPTS,
        OPT_DIAGNOSTICOUTPUT, OPT_MAXSUBINTERVALS, OPT_RTOL, OPT_ADDGRIDPOINTS,
        OPT_SUBINTERVALS, colsys, evalSolution, getSolutionGrid
    using ForwardDiff: ForwardDiff
    using RecursiveArrayTools: DiffEqArray
    using SciMLBase: SciMLBase, BVProblem, TwoPointBVProblem, ReturnCode, LinearInterpolation,
        AbstractDiffEqInterpolation
    using SciMLLogging: @SciMLMessage

    struct COLSYSInterpolation{S} <: AbstractDiffEqInterpolation
        solution::S
    end

    const COLSYS_NATIVE_LOCK = ReentrantLock()

    SciMLBase.interp_summary(::COLSYSInterpolation) = "COLSYS collocation polynomial"

    function (interp::COLSYSInterpolation)(t::Real, idxs, deriv, p, continuity::Symbol = :left)
        native = interp.solution
        native === nothing && throw(ArgumentError("COLSYS returned no solution to interpolate."))
        deriv === Val{0} || throw(ArgumentError("COLSYS interpolation supports state values only."))
        tnative = Float64(t)
        native.t_a <= tnative <= native.t_b || throw(DomainError(t, "COLSYS evaluation outside tspan."))
        u = lock(COLSYS_NATIVE_LOCK) do
            evalSolution(native, tnative)
        end
        return idxs === nothing ? u : u[idxs]
    end

    function (interp::COLSYSInterpolation)(ts::AbstractVector, idxs, deriv, p, continuity::Symbol = :left)
        return DiffEqArray([interp(t, idxs, deriv, p, continuity) for t in ts], ts)
    end

    function (interp::COLSYSInterpolation)(out, t::Real, idxs, deriv, p, continuity::Symbol)
        out .= interp(t, idxs, deriv, p, continuity)
        return out
    end

    function (interp::COLSYSInterpolation)(out, ts::AbstractVector, idxs, deriv, p, continuity::Symbol)
        values = interp(ts, idxs, deriv, p, continuity).u
        length(out) == length(values) ||
            throw(DimensionMismatch("output storage must have one entry per time point"))
        for i in eachindex(out, values)
            if values[i] isa AbstractArray
                copyto!(out[i], values[i])
            else
                out[i] = values[i]
            end
        end
        return out
    end

    function native_time(t, label)
        tnative = Float64(t)
        isfinite(tnative) ||
            throw(ArgumentError("COLSYS requires $label to be representable as a finite `Float64`."))
        return tnative
    end

    function SciMLBase.__solve(
            prob::BVProblem, alg::COLSYS; maxiters = nothing,
            reltol = 1.0e-3, dt = 0.0, saveat = nothing, verbose = true, kwargs...
        )
        maxiters === nothing || throw(ArgumentError("COLSYS does not support `maxiters`."))
        isempty(kwargs) || throw(
            ArgumentError(
                "COLSYS does not support keyword arguments: $(join(sort!(string.(collect(keys(kwargs)))), ", "))."
            )
        )

        verbose_spec = _process_verbose_param(verbose)
        t₀, t₁ = prob.tspan
        t₀ = native_time(t₀, "the lower `tspan` endpoint")
        t₁ = native_time(t₁, "the upper `tspan` endpoint")
        t₀ < t₁ ||
            throw(ArgumentError("COLSYS requires an increasing `tspan` after conversion to `Float64`."))
        dt = native_time(dt, "`dt`")
        dt >= 0 || throw(ArgumentError("COLSYS requires a nonnegative `dt`."))
        capacity = alg.max_num_subintervals
        capacity >= 6 || throw(ArgumentError("COLSYS requires `max_num_subintervals` of at least 6."))

        n = __initial_guess_length(prob.u0)
        n == 0 && throw(ArgumentError("COLSYS requires at least one initial guess sample."))
        u0 = __extract_u0(prob.u0, prob.p, t₀)
        u0 isa AbstractVector ||
            throw(ArgumentError("COLSYS requires a vector-valued initial state."))

        sample_times = n > 1 ? __extract_mesh(prob.u0, t₀, t₁, n - 1) : [t₀, t₁]
        guess_state = if n > 1
            all(>(0), diff(sample_times)) ||
                throw(ArgumentError("COLSYS initial guess times must be strictly increasing."))
            samples = eachcol(__flatten_initial_guess(prob.u0))
            interpolation = LinearInterpolation(sample_times, samples)
            t -> interpolation(
                clamp(t, first(sample_times), last(sample_times)), nothing, Val{0}, prob.p
            )
        elseif prob.u0 isa Function
            t -> __initial_guess(prob.u0, prob.p, t)
        else
            _ -> u0
        end

        initial_mesh = if dt > 0
            cld(t₁ - t₀, float(dt)) <= capacity ||
                throw(ArgumentError("COLSYS initial mesh exceeds `max_num_subintervals`."))
            __extract_mesh(nothing, t₀, t₁, float(dt))
        else
            n >= 1 || throw(ArgumentError("`dt` must be positive when the initial guess supplies no mesh."))
            sample_times
        end
        initial_points = filter(t -> t₀ < t < t₁, Float64.(initial_mesh))

        output_times = if saveat === nothing
            nothing
        elseif saveat isa Real
            savestep = native_time(saveat, "the `saveat` interval")
            savestep > 0 || throw(ArgumentError("COLSYS requires a positive `saveat` interval."))
            times = [t₀]
            append!(times, collect((t₀ + savestep):savestep:t₁))
            last(times) == t₁ || push!(times, t₁)
            times
        elseif saveat isa AbstractVector && issorted(saveat)
            times = Float64.(collect(saveat))
            all(isfinite, times) && all(t -> t₀ <= t <= t₁, times) ||
                throw(ArgumentError("COLSYS `saveat` times must be finite `Float64` values in `tspan`."))
            times
        else
            throw(ArgumentError("COLSYS `saveat` must be a positive interval or sorted times in `tspan`."))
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
            bcresid_prototype = if prob.f.bcresid_prototype !== nothing
                prob.f.bcresid_prototype.x
            else
                first(prob.f.bc)(u0, prob.p), last(prob.f.bc)(u0, prob.p)
            end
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
            zeta = Float64.(collect(alg.zeta))
            all(isfinite, zeta) ||
                throw(ArgumentError("COLSYS requires finite `Float64` `zeta` values."))
            issorted(zeta) || throw(ArgumentError("COLSYS requires `zeta` in ascending order."))
            bc = alg.bc_func
            Dbc = alg.dbc_func
            fixed_points = filter(t -> t₀ < t < t₁, zeta)
        end

        length(unique(vcat(initial_points, Float64.(fixed_points)))) < capacity ||
            throw(ArgumentError("COLSYS initial mesh with boundary points exceeds `max_num_subintervals`."))

        opt = OptionsODE(
            OPT_BVPCLASS => alg.bvpclass, OPT_COLLOCATIONPTS => alg.collocationpts,
            OPT_DIAGNOSTICOUTPUT => alg.diagnostic_output, OPT_MAXSUBINTERVALS => alg.max_num_subintervals,
            OPT_RTOL => reltol, OPT_ADDGRIDPOINTS => fixed_points, OPT_SUBINTERVALS => initial_points
        )

        guess = (t, u, du) -> begin
            u .= guess_state(t)
            rhs(t, u, du)
            return nothing
        end

        sol, retcode, stats = lock(COLSYS_NATIVE_LOCK) do
            colsys([t₀, t₁], orders, zeta, rhs, Drhs, bc, Dbc, guess, opt)
        end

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

        destats = SciMLBase.DEStats(
            stats["no_rhs_calls"], 0, 0, 0, stats["no_jac_calls"], 0, 0, 0, 0, 0, 0, 0, 0
        )

        # A storage-limit exit may still contain a usable approximation. Singular,
        # nonconverged, and invalid-input exits can leave uninitialized coefficients.
        has_workspace = (retcode > 0 || retcode == -1) && !isempty(sol.FSPACE)
        grid = has_workspace ? getSolutionGrid(sol) : Float64[]
        if isempty(grid)
            return SciMLBase.build_solution(
                prob, alg, Float64[], Vector{Float64}[];
                interp = COLSYSInterpolation(nothing), retcode = ReturnCode.Failure,
                calculate_error = false, stats = destats, original = (sol, retcode, stats)
            )
        end

        # BVPInterface 0.1 returns the first n grid points of the n+1 native nodes.
        mesh = output_times === nothing ? [filter(<(t₁), grid); t₁] : output_times
        saved_values = lock(COLSYS_NATIVE_LOCK) do
            [evalSolution(sol, t) for t in mesh]
        end
        return SciMLBase.build_solution(
            prob, alg, mesh, saved_values;
            interp = COLSYSInterpolation(sol), dense = true,
            retcode = retcode > 0 ? ReturnCode.Success : ReturnCode.Failure,
            stats = destats, original = (sol, retcode, stats)
        )
    end

end
