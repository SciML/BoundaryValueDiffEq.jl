function SciMLBase.__solve(prob::BVProblem, alg_::Shooting; kwargs...)
    return __solve_shooting(prob, alg_; kwargs...)
end

function __solve_shooting(
        prob::BVProblem, alg_::Shooting; abstol = 1.0e-6,
        odesolve_kwargs = (;), nlsolve_kwargs = (; abstol),
        optimize_kwargs = (; abstol), verbose = true, restart_guess = nothing, kwargs...
    )
    verbose_spec = _process_verbose_param(verbose)

    # Setup the problem
    if prob.u0 isa AbstractArray{<:Number}
        u0 = prob.u0
    elseif prob.u0 isa Number
        # Scalar BVP case
        u0 = [prob.u0]
    else
        @SciMLMessage(
            "Initial guess provided, but will be ignored for Shooting.",
            verbose_spec,
            :shooting_initial_guess
        )
        u0 = __extract_u0(prob.u0, prob.p, first(prob.tspan))
    end

    alg = concretize_jacobian_algorithm(alg_, prob)
    (; diffmode) = alg.jac_alg

    bcresid_prototype, resid_size = __get_bcresid_prototype(prob, u0)
    iip = Val(isinplace(prob))
    bc, u0, u0_size = prob.f.bc, deepcopy(u0), size(u0)
    @assert (_unwrap_val(iip) || isnothing(alg_.optimize)) "Out-of-place constraints don't allow optimization solvers "
    resid_prototype = __vec(bcresid_prototype)

    # Construct the residual function
    actual_ode_kwargs = (; kwargs..., odesolve_kwargs...)
    # For TwoPointBVPs we don't need to save every step
    if prob.problem_type isa TwoPointBVProblem
        ode_kwargs = (; save_everystep = false, actual_ode_kwargs...)
    else
        ode_kwargs = actual_ode_kwargs
    end
    if restart_guess !== nothing && !all(isfinite, u0) && all(isfinite, restart_guess)
        copyto!(u0, restart_guess)
    end
    internal_prob = ODEProblem{_unwrap_val(iip)}(prob.f, u0, prob.tspan, prob.p)
    if restart_guess !== nothing && !all(isfinite, u0)
        return __shooting_initial_failure(internal_prob, alg.ode_alg)
    end
    alternate = nothing
    if restart_guess !== nothing
        transferred = copy(u0)
        probe_cache = SciMLBase.__init(internal_prob, alg.ode_alg; ode_kwargs...)
        probe_loss = __single_shooting_make_loss(
            iip, probe_cache, bc, u0_size, prob.problem_type, resid_size, length(resid_prototype)
        )
        seed_problem = __construct_internal_problem(
            prob, alg, probe_loss, nothing, spzeros(eltype(u0), length(resid_prototype), length(u0)),
            resid_prototype, u0, prob.p, length(u0), 1, nothing, iip
        )
        __select_restart_guess!(seed_problem, restart_guess) ||
            return __shooting_initial_failure(internal_prob, alg.ode_alg)
        candidate = transferred == u0 ? restart_guess : transferred
        candidate == u0 || (alternate = candidate)
        internal_prob = remake(internal_prob; u0)
    end

    function solve_from_seed(odeprob, seed)
        ode_cache_loss_fn = SciMLBase.__init(odeprob, alg.ode_alg; ode_kwargs...)
        loss_fn = __single_shooting_make_loss(
            iip, ode_cache_loss_fn, bc, u0_size, prob.problem_type, resid_size, length(resid_prototype)
        )
        y_ = similar(resid_prototype)
        jac_cache = __single_shooting_make_jac_cache(iip, y_, diffmode, seed)
        ode_cache_jac_fn = __single_shooting_jacobian_ode_cache(
            odeprob, jac_cache, __cache_trait(diffmode),
            diffmode, seed, alg.ode_alg; ode_kwargs...
        )
        loss_fnₚ = __single_shooting_make_loss_p(
            iip, prob.p, ode_cache_jac_fn, bc, u0_size, prob.problem_type, resid_size, length(resid_prototype)
        )
        jac_prototype = __single_shooting_compute_jac_prototype(
            iip, loss_fnₚ, y_, jac_cache, diffmode, seed
        )
        jac_fn = __single_shooting_make_jac_fn(iip, jac_cache, diffmode, loss_fnₚ, y_, jac_prototype)
        nlprob = __construct_internal_problem(
            prob, alg, loss_fn, jac_fn, jac_prototype,
            resid_prototype, seed, prob.p, length(seed), 1, nothing, iip
        )
        solve_alg = __concrete_solve_algorithm(nlprob, alg.nlsolve, alg.optimize)
        solve_kwargs = __concrete_kwargs(alg.nlsolve, alg.optimize, nlsolve_kwargs, optimize_kwargs, verbose_spec)
        return nlprob, __internal_solve(nlprob, solve_alg; solve_kwargs...)
    end

    initial_u = restart_guess === nothing ? u0 : copy(u0)
    nlprob, nlsol = solve_from_seed(internal_prob, u0)
    if restart_guess !== nothing && !SciMLBase.successful_retcode(nlsol)
        best = __best_restart_iterate(nlprob, initial_u, nlsol.u)
        if alternate !== nothing && isfinite(__restart_residual_norm(nlprob, alternate))
            alternate_u = similar(u0)
            copyto!(alternate_u, alternate)
            alternate_prob, alternate_sol = solve_from_seed(remake(internal_prob; u0 = alternate_u), alternate_u)
            if SciMLBase.successful_retcode(alternate_sol) ||
                    __best_restart_iterate(nlprob, alternate_sol.u, best) === alternate_sol.u
                nlprob, nlsol, best = alternate_prob, alternate_sol, alternate_sol.u
            end
        end
        nlsol = __retain_restart_solution(nlprob, nlsol, best)
    end

    # There is no way to reinit with the same cache with different cache. But not saving
    # the internal values gives a significant speedup. So we just create a new cache
    internal_prob_final = ODEProblem{_unwrap_val(iip)}(
        prob.f, reshape(nlsol.u, u0_size), prob.tspan, prob.p
    )
    odesol = __solve(internal_prob_final, alg.ode_alg; actual_ode_kwargs...)

    return __build_solution(prob, odesol, nlsol)
end

function __shooting_initial_failure(odeprob, ode_alg)
    return SciMLBase.build_solution(
        odeprob, ode_alg, [first(odeprob.tspan)], [odeprob.u0];
        retcode = ReturnCode.InitialFailure, calculate_error = false
    )
end

function __shooting_reached_end(cache, sol, endpoint)
    return SciMLBase.successful_retcode(sol) && cache.t == endpoint
end

__shooting_residual_valid(::StandardBVProblem, cache, sol) = SciMLBase.successful_retcode(sol)
function __shooting_residual_valid(::TwoPointBVProblem, cache, sol)
    return __shooting_reached_end(cache, sol, last(sol.prob.tspan))
end

# Helper functions with Val dispatch for type stability

# Loss function creation
function __single_shooting_make_loss(
        ::Val{true}, ode_cache, bc, u0_size, problem_type, resid_size, resid_length
    )
    return @closure (
        du,
        u,
        p,
    ) -> __single_shooting_loss!(
        du, u, p, ode_cache, bc, u0_size, problem_type, resid_size
    )
end

function __single_shooting_make_loss(
        ::Val{false}, ode_cache, bc, u0_size, problem_type, resid_size, resid_length
    )
    return @closure (
        u,
        p,
    ) -> __single_shooting_loss(
        u, p, ode_cache, bc, u0_size, problem_type, resid_length
    )
end

# Jacobian cache creation
function __single_shooting_make_jac_cache(::Val{true}, y_, diffmode, u0)
    return DI.prepare_jacobian(nothing, y_, diffmode, vec(u0); strict = Val(false))
end

function __single_shooting_make_jac_cache(::Val{false}, y_, diffmode, u0)
    return DI.prepare_jacobian(nothing, diffmode, vec(u0); strict = Val(false))
end

# Loss function for jacobian computation (with fixed p)
function __single_shooting_make_loss_p(
        ::Val{true}, p, ode_cache, bc, u0_size, problem_type, resid_size, resid_length
    )
    return @closure (
        du,
        u,
    ) -> __single_shooting_loss!(
        du, u, p, ode_cache, bc, u0_size, problem_type, resid_size
    )
end

function __single_shooting_make_loss_p(
        ::Val{false}, p, ode_cache, bc, u0_size, problem_type, resid_size, resid_length
    )
    return @closure (u) -> __single_shooting_loss(
        u, p, ode_cache, bc, u0_size, problem_type, resid_length
    )
end

# Jacobian prototype computation
function __single_shooting_compute_jac_prototype(
        ::Val{true}, loss_fnₚ, y_, jac_cache, diffmode, u0
    )
    return DI.jacobian(loss_fnₚ, y_, jac_cache, diffmode, vec(u0))
end

function __single_shooting_compute_jac_prototype(
        ::Val{false}, loss_fnₚ, y_, jac_cache, diffmode, u0
    )
    return DI.jacobian(loss_fnₚ, jac_cache, diffmode, vec(u0))
end

# Jacobian function creation
function __single_shooting_make_jac_fn(
        ::Val{true}, jac_cache, diffmode, loss_fnₚ, y_, jac_prototype
    )
    return @closure (
        J, u, p,
    ) -> __single_shooting_jacobian!(J, u, jac_cache, diffmode, loss_fnₚ, y_)
end

function __single_shooting_make_jac_fn(
        ::Val{false}, jac_cache, diffmode, loss_fnₚ, y_, jac_prototype
    )
    return @closure (
        u,
        p,
    ) -> __single_shooting_jacobian(
        jac_prototype, u, jac_cache, diffmode, loss_fnₚ
    )
end

# Original loss and jacobian functions

function __single_shooting_loss!(
        resid_, u0_, p, cache, bc::BC, u0_size,
        pt::TwoPointBVProblem, (resida_size, residb_size)
    ) where {BC}
    resida = @view resid_[1:prod(resida_size)]
    residb = @view resid_[(prod(resida_size) + 1):end]
    resid = (reshape(resida, resida_size), reshape(residb, residb_size))

    SciMLBase.reinit!(cache, reshape(u0_, u0_size))
    odesol = solve!(cache)
    if !__shooting_residual_valid(pt, cache, odesol)
        fill!(resid_, Inf)
        return nothing
    end

    eval_bc_residual!(resid, pt, bc, odesol, p)

    return nothing
end

function __single_shooting_loss!(
        resid_, u0_, p, cache, bc::BC, u0_size,
        pt::StandardBVProblem, resid_size
    ) where {BC}
    resid = reshape(resid_, resid_size)

    SciMLBase.reinit!(cache, reshape(u0_, u0_size))
    odesol = solve!(cache)
    if !__shooting_residual_valid(pt, cache, odesol)
        fill!(resid_, Inf)
        return nothing
    end

    eval_bc_residual!(resid, pt, bc, odesol, p)

    return nothing
end

function __single_shooting_loss(u, p, cache, bc::BC, u0_size, pt, resid_length) where {BC}
    SciMLBase.reinit!(cache, reshape(u, u0_size))
    odesol = solve!(cache)
    if !__shooting_residual_valid(pt, cache, odesol)
        return fill!(similar(u, resid_length), Inf)
    end
    return __vec(eval_bc_residual(pt, bc, odesol, p))
end

function __single_shooting_jacobian!(J, u, jac_cache, diffmode, loss_fn::L, fu) where {L}
    DI.jacobian!(loss_fn, fu, J, jac_cache, diffmode, __vec(u))
    return J
end

function __single_shooting_jacobian(J, u, jac_cache, diffmode, loss_fn::L) where {L}
    DI.jacobian!(loss_fn, J, jac_cache, diffmode, __vec(u))
    return J
end

function __single_shooting_jacobian_ode_cache(
        prob, jac_cache, ::NoDiffCacheNeeded, diffmode, u0, ode_alg; kwargs...
    )
    return SciMLBase.__init(remake(prob; u0), ode_alg; kwargs...)
end

function __single_shooting_jacobian_ode_cache(
        prob, jac_cache, ::DiffCacheNeeded, diffmode, u0, ode_alg; kwargs...
    )
    T_dual = eltype(overloaded_input_type(jac_cache))
    xduals = zeros(T_dual, size(u0))
    prob_ = remake(prob; u0 = reshape(xduals, size(u0)), tspan = eltype(xduals).(prob.tspan))
    return SciMLBase.__init(prob_, ode_alg; kwargs...)
end
