@concrete struct MIRKCache{iip, T, use_both, diffcache, tune_parameters} <:
    AbstractBoundaryValueDiffEqCache
    order::Int                 # The order of MIRK method
    stage::Int                 # The state of MIRK method
    M::Int                     # The number of equations
    in_size
    f
    mass_matrix
    algebraic_indices
    bc
    prob                       # BVProblem
    problem_type               # StandardBVProblem
    p                          # Parameters
    alg                        # MIRK methods
    TU                         # MIRK Tableau
    ITU                        # MIRK Interpolation Tableau
    f_prototype
    bcresid_prototype
    # Everything below gets resized in adaptive methods
    mesh                       # Discrete mesh
    mesh_dt                    # Step size
    k_discrete                 # Stage information associated with the discrete Runge-Kutta method
    k_interp                   # Stage information associated with the discrete Runge-Kutta method
    y
    y₀
    y₀_flat                    # Flat Vector{T} mirror of y₀ used as nlprob u0 to keep
    # LinearSolve / NonlinearSolveBase happy (they require a
    # concrete `Vector{T}`, not the `Base.ReshapedArray` that
    # `vec(::VectorOfArray)` returns under RAT v4).
    residual
    # Scratch caches used outside collocation are never resized
    fᵢ_cache
    fᵢ₂_cache
    # One scratch cache per mesh interval, so backend work items do not alias
    collocation_cache
    errors
    new_stages
    resid_size
    singular_term
    nlsolve_kwargs
    optimize_kwargs
    kwargs
    verbose
    # Element-type-adaptive buffer for the boundary-condition EvalSol. The residual can
    # be differentiated directly (e.g. a line-search directional derivative), so the
    # solution handed to the BCs may carry ForwardDiff.Duals; the lazy cache allocates a
    # matching-eltype buffer on demand and reuses it across calls.
    eval_sol_cache
    restart_guess
end

Base.eltype(::MIRKCache{iip, T, use_both}) where {iip, T, use_both} = T

function SciMLBase.__init(
        prob::BVProblem, alg::AbstractMIRK; dt = 0.0, abstol = 1.0e-6, adaptive = true,
        controller = DefectControl(), nlsolve_kwargs = (; abstol),
        optimize_kwargs = (; abstol), verbose = DEFAULT_VERBOSE, kwargs...
    )
    verbose_spec = _process_verbose_param(verbose)
    @set! alg.jac_alg = concrete_jacobian_algorithm(alg.jac_alg, prob, alg)
    iip = isinplace(prob)
    diffcache = __cache_trait(alg.jac_alg)
    @assert (iip || isnothing(alg.optimize)) "Out-of-place constraints don't allow optimization solvers "

    tune_parameters = haskey(prob.kwargs, :tune_parameters)
    if tune_parameters
        prob.p isa SciMLBase.NullParameters &&
            throw(ArgumentError("`tune_parameters` is true but `prob.p` is not set."))
    end

    constraint = (!isnothing(prob.f.inequality)) ||
        (!isnothing(prob.f.equality)) ||
        (!isnothing(prob.lb)) ||
        (!isnothing(prob.ub))

    t₀, t₁ = prob.tspan
    ig, T,
        N,
        Nig,
        u0 = __extract_problem_details(prob; dt, check_positive_dt = true, tune_parameters)
    mesh = __extract_mesh(prob.u0, t₀, t₁, Nig)
    mesh_dt = diff(mesh)

    chunksize = pickchunksize(N * (Nig - 1))
    __alloc = @closure x -> __maybe_allocate_diffcache(vec(zero(x)), chunksize, alg.jac_alg)

    fᵢ_cache = __alloc(zero(u0))
    fᵢ₂_cache = vec(zero(u0))
    collocation_cache = [__alloc(zero(u0)) for _ in 1:Nig]

    # Don't flatten this here, since we need to expand it later if needed
    y₀ = __initial_guess_on_mesh(prob.u0, mesh, prob.p; tune_parameters)
    y₀_flat = collect(vec(y₀))

    y = __alloc.(copy.(y₀.u))
    TU, ITU = constructMIRK(alg, T)
    stage = alg_stage(alg)
    f_prototype = if isnothing(prob.f.f_prototype)
        constraint ? __vec(u0) : nothing
    else
        __vec(prob.f.f_prototype)
    end
    L_f_prototype = isnothing(f_prototype) ? N : length(f_prototype)

    k_discrete = if !constraint
        [
            __maybe_allocate_diffcache(safe_similar(u0, N, stage), chunksize, alg.jac_alg)
                for _ in 1:Nig
        ]
    else
        [
            __maybe_allocate_diffcache(safe_similar(u0, L_f_prototype, stage), chunksize, alg.jac_alg)
                for _ in 1:Nig
        ]
    end
    k_interp = if !constraint
        VectorOfArray([safe_similar(u0, N, ITU.s_star - stage) for _ in 1:Nig])
    else
        VectorOfArray([safe_similar(u0, L_f_prototype, ITU.s_star - stage) for _ in 1:Nig])
    end

    bcresid_prototype, resid₁_size = __get_bcresid_prototype(prob.problem_type, prob, u0)

    residual = if iip
        if !constraint
            if prob.problem_type isa TwoPointBVProblem
                vcat([__alloc(__vec(bcresid_prototype))], __alloc.(copy.(@view(y₀.u[2:end]))))
            else
                vcat([__alloc(bcresid_prototype)], __alloc.(copy.(@view(y₀.u[2:end]))))
            end
        else
            if prob.problem_type isa TwoPointBVProblem
                vcat(
                    [__alloc(__vec(bcresid_prototype))], __alloc.(
                        copy.(
                            [
                                f_prototype
                                    for _ in 1:Nig
                            ]
                        )
                    )
                )
            else
                vcat(
                    [__alloc(bcresid_prototype)], __alloc.(
                        copy.(
                            [
                                f_prototype
                                    for _ in 1:Nig
                            ]
                        )
                    )
                )
            end
        end
    else
        nothing
    end

    use_both = __use_both_error_control(controller)
    errors = if !constraint
        VectorOfArray(
            [
                safe_similar(u0, ifelse(adaptive, N, 0))
                    for _ in 1:ifelse(use_both, 2Nig, Nig)
            ]
        )
    else
        VectorOfArray(
            [
                safe_similar(u0, ifelse(adaptive, L_f_prototype, 0))
                    for _ in 1:ifelse(use_both, 2Nig, Nig)
            ]
        )
    end
    new_stages = if !constraint
        VectorOfArray([safe_similar(u0, N) for _ in 1:Nig])
    else
        VectorOfArray([safe_similar(u0, L_f_prototype) for _ in 1:Nig])
    end

    # Transform the functions to handle non-vector inputs
    bcresid_prototype = __vec(bcresid_prototype)
    f,
        bc = if u0 isa AbstractVector
        f_wrapped = prob.f
        bc_wrapped = prob.f.bc
        if tune_parameters && SciMLStructures.isscimlstructure(prob.p)
            tunable_part, repack, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), prob.p)
            l_parameters = length(tunable_part)
            f_wrapped = @closure (
                du,
                u,
                p,
                t,
            ) -> begin
                @inbounds @views begin
                    _p = repack(u[(end - l_parameters + 1):end])
                    prob.f(du, u, _p, t)
                    fill!(du[(end - l_parameters + 1):end], zero(eltype(du)))
                end
                return nothing
            end
        elseif tune_parameters
            l_parameters = length(prob.p)
            f_wrapped = @closure (
                du,
                u,
                p,
                t,
            ) -> begin
                @inbounds @views begin
                    prob.f(du, u, u[(end - l_parameters + 1):end], t)
                    fill!(du[(end - l_parameters + 1):end], zero(eltype(du)))
                end
                return nothing
            end
        end
        f_wrapped, bc_wrapped
    elseif iip
        vecf! = @closure (du, u, p, t) -> __vec_f!(du, u, p, t, prob.f, size(u0))
        vecbc! = if !(prob.problem_type isa TwoPointBVProblem)
            @closure (r, u, p, t) -> __vec_bc!(r, u, p, t, prob.f.bc, resid₁_size, size(u0))
        else
            (
                @closure(
                    (
                        r, u,
                        p,
                    ) -> __vec_bc!(r, u, p, first(prob.f.bc), resid₁_size[1], size(u0))
                ),
                @closure(
                    (
                        r, u, p,
                    ) -> __vec_bc!(r, u, p, last(prob.f.bc), resid₁_size[2], size(u0))
                ),
            )
        end
        vecf!, vecbc!
    else
        vecf = @closure (u, p, t) -> __vec_f(u, p, t, prob.f, size(u0))
        vecbc = if !(prob.problem_type isa TwoPointBVProblem)
            @closure (u, p, t) -> __vec_bc(u, p, t, prob.f.bc, size(u0))
        else
            (
                @closure((u, p) -> __vec_bc(u, p, first(prob.f.bc), size(u0))),
                @closure((u, p) -> __vec_bc(u, p, last(prob.f.bc), size(u0))),
            )
        end
        vecf, vecbc
    end

    # Initial guess objects (`ODESolution`, `VectorOfArray`, functions, ...) must be
    # stripped down to the extracted `u0` vector here: under RecursiveArrayTools v4
    # `AbstractVectorOfArray <: AbstractArray`, so a plain `isa AbstractArray` check
    # would embed e.g. an entire previous solution's type in the cache and force
    # recompilation of all downstream code against it (issue #500).
    prob_ = if !(prob.u0 isa AbstractArray) || prob.u0 isa AbstractVectorOfArray
        remake(prob; u0)
    else
        prob
    end

    algebraic_indices = __get_algebraic_indices(prob.f.mass_matrix)
    __check_dae_adaptivity(algebraic_indices, adaptive)

    return MIRKCache{iip, T, use_both, typeof(diffcache), tune_parameters}(
        alg_order(alg), stage, N, size(u0), f, prob.f.mass_matrix, algebraic_indices, bc, prob_, prob.problem_type, prob.p, alg,
        TU, ITU, f_prototype, bcresid_prototype, mesh, mesh_dt, k_discrete, k_interp, y,
        y₀, y₀_flat, residual, fᵢ_cache, fᵢ₂_cache, collocation_cache, errors,
        new_stages, resid₁_size, prob.singular_term, nlsolve_kwargs, optimize_kwargs,
        (; abstol, dt, adaptive, controller, tune_parameters, kwargs...), verbose_spec,
        LazyBufferCache(), __make_restart_seed(prob, mesh, y₀.u; tune_parameters, adaptive)
    )
end

"""
    __expand_cache!(cache::MIRKCache)

After redistributing or halving the mesh, this function expands the required vectors to
match the length of the new mesh.
"""
function __expand_cache!(cache::MIRKCache{iip, T, use_both}) where {iip, T, use_both}
    Nₙ = length(cache.mesh)
    __resize!(cache.k_discrete, Nₙ - 1, cache.M)
    __resize!(cache.k_interp.u, Nₙ - 1, cache.M)
    __resize!(cache.y, Nₙ, cache.M)
    __resize!(cache.y₀.u, Nₙ, cache.M)
    resize!(cache.y₀_flat, Nₙ * cache.M)
    __resize!(cache.residual, Nₙ, cache.M)
    __resize!(cache.collocation_cache, Nₙ - 1, cache.M)
    __resize!(cache.errors.u, ifelse(use_both, 2 * (Nₙ - 1), (Nₙ - 1)), cache.M)
    __resize!(cache.new_stages.u, Nₙ - 1, cache.M)
    return cache
end

function SciMLBase.solve!(
        cache::MIRKCache{
            iip, T, use_both, diffcache,
            tune_parameters,
        }
    ) where {iip, T, use_both, diffcache, tune_parameters}
    (abstol, adaptive, controller, _), _ = __split_kwargs(; cache.kwargs...)
    info::ReturnCode.T = ReturnCode.Success
    prob = cache.prob
    length_u = cache.in_size

    # We do the first iteration outside the loop to preserve type-stability of the
    # `original` field of the solution
    sol_nlprob, info, error_norm, retry =
        __perform_mirk_iteration(cache, abstol, adaptive, controller, nothing)

    if adaptive
        while SciMLBase.successful_retcode(info) && error_norm > abstol
            sol_nlprob, info, error_norm, retry =
                __perform_mirk_iteration(cache, abstol, adaptive, controller, retry)
        end
    end

    # Parameter estimation, put the estimated parameters to sol.prob.p
    if tune_parameters && SciMLStructures.isscimlstructure(prob.p)
        tunable_part, repack, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), prob.p)
        length_u = cache.M - length(tunable_part)
        new_p = repack(cache.y₀.u[1][(length_u + 1):end])
        prob = remake(prob; p = new_p)
        foreach(x -> resize!(x, length_u), cache.y₀.u)
        resize!(cache.fᵢ₂_cache, length_u)
    elseif tune_parameters
        length_u = cache.M - length(prob.p)
        prob = remake(prob; p = cache.y₀.u[1][(length_u + 1):end])
        foreach(x -> resize!(x, length_u), cache.y₀.u)
        resize!(cache.fᵢ₂_cache, length_u)
    end

    u = recursivecopy(cache.y₀)

    interpolation = __build_interpolation(cache, u.u)

    odesol = SciMLBase.build_solution(
        prob, cache.alg, cache.mesh, u.u; interp = interpolation, retcode = info
    )
    return __build_solution(prob, odesol, sol_nlprob)
end

function __perform_mirk_iteration(
        cache::MIRKCache, abstol, adaptive::Bool, controller::AbstractErrorControl, retry
    )
    # Refresh the flat mirror from the structured guess (in-place; no fresh allocation
    # per outer iteration). NonlinearSolve / LinearSolve still see a `Vector{T}`.
    copyto!(cache.y₀_flat, vec(cache.y₀))
    fallback = retry === nothing ? nothing : retry.fallback
    nlprob = __construct_problem(cache, cache.y₀_flat, copy(cache.y₀), fallback)
    if nlprob === nothing && __mirk_zero_seed_allowed(cache, retry)
        nlprob = __construct_problem(
            cache, cache.y₀_flat, copy(cache.y₀), zero(cache.y₀_flat)
        )
    end
    if nlprob === nothing
        copyto!(resize!(cache.mesh, length(retry.mesh)), retry.mesh)
        copyto!(resize!(cache.mesh_dt, length(retry.mesh_dt)), retry.mesh_dt)
        __expand_cache!(cache)
        copyto!(cache.y₀_flat, retry.u)
        recursive_unflatten!(cache.y₀, retry.u)
        __restart_residual_norm(retry.prob, retry.u)
        interp_setup!(cache)
        return retry.sol, retry.info, 2 * abstol, nothing
    end
    solve_alg = __concrete_solve_algorithm(nlprob, cache.alg.nlsolve, cache.alg.optimize)
    kwargs = __concrete_kwargs(
        cache.alg.nlsolve, cache.alg.optimize, cache.nlsolve_kwargs, cache.optimize_kwargs,
        cache.verbose
    )
    initial_u = adaptive ? copy(nlprob.u0) : nlprob.u0
    sol_nlprob = __internal_solve(nlprob, solve_alg; kwargs...)
    if retry !== nothing && !SciMLBase.successful_retcode(sol_nlprob.retcode)
        best = __best_restart_iterate(nlprob, initial_u, sol_nlprob.u)
        tried = [initial_u]
        for candidate in __mirk_retry_candidates(cache, retry)
            any(==(candidate), tried) && continue
            push!(tried, candidate)
            isfinite(__restart_residual_norm(nlprob, candidate)) || continue
            candidate_u = similar(cache.y₀_flat)
            copyto!(candidate_u, candidate)
            recursive_unflatten!(cache.y₀, candidate_u)
            candidate_prob = __construct_problem(cache, candidate_u, copy(cache.y₀))
            candidate_sol = __internal_solve(candidate_prob, solve_alg; kwargs...)
            if SciMLBase.successful_retcode(candidate_sol.retcode)
                nlprob, sol_nlprob = candidate_prob, candidate_sol
                break
            end
            if __best_restart_iterate(nlprob, candidate_sol.u, best) === candidate_sol.u
                best = candidate_sol.u
                nlprob, sol_nlprob = candidate_prob, candidate_sol
            end
        end
        __restart_residual_norm(nlprob, sol_nlprob.u)
    end
    recursive_unflatten!(cache.y₀, sol_nlprob.u)

    error_norm = 2 * abstol

    # Early terminate if non-adaptive
    adaptive || return sol_nlprob, sol_nlprob.retcode, error_norm, nothing

    info::ReturnCode.T = sol_nlprob.retcode

    if info == ReturnCode.Success # Nonlinear Solve was successful
        estimate = error_estimate!(cache, controller, cache.errors, sol_nlprob, solve_alg, abstol)
        error_norm, info = estimate
        length(estimate) == 3 && estimate[3] && return sol_nlprob, info, error_norm, nothing
    end

    if info == ReturnCode.Success # Nonlinear Solve Successful and defect norm is acceptable
        if error_norm > abstol
            # We construct a new mesh to equidistribute the defect
            mesh, mesh_dt, _, info = mesh_selector!(cache, controller)
            if info == ReturnCode.Success
                seed = [similar(first(cache.y₀.u)) for _ in cache.mesh]
                for (i, m) in enumerate(cache.mesh)
                    interp_eval!(seed[i], cache, m, mesh, mesh_dt)
                end
                fallback = __sample_restart_seed(cache.restart_guess, cache.mesh)
                retry = mirk_restart!(
                    cache, seed, fallback, mesh, mesh_dt, nlprob,
                    sol_nlprob, sol_nlprob.u, ReturnCode.Unstable, false
                )
                return sol_nlprob, ReturnCode.Success, 2 * abstol, retry
            end
        end
    else
        best = __best_restart_iterate(nlprob, initial_u, sol_nlprob.u)
        if best !== sol_nlprob.u
            recursive_unflatten!(cache.y₀, best)
            sol_nlprob = __retain_restart_solution(nlprob, sol_nlprob, best)
        end
        if 2 * (length(cache.mesh) - 1) > cache.alg.max_num_subintervals
            __restart_residual_norm(nlprob, best)
            all(isfinite, best) && interp_setup!(cache)
            return sol_nlprob, info, error_norm, nothing
        end

        mesh, mesh_dt = copy(cache.mesh), copy(cache.mesh_dt)
        fine_mesh, fine_dt = half_mesh!(copy(mesh), copy(mesh_dt))
        fallback = __sample_restart_seed(cache.restart_guess, fine_mesh)
        seed = fallback
        if all(isfinite, best)
            seed = __interpolate_restart_guess(mesh, cache.y₀.u, fine_mesh)
        end
        copyto!(resize!(cache.mesh, length(fine_mesh)), fine_mesh)
        copyto!(resize!(cache.mesh_dt, length(fine_dt)), fine_dt)
        retry = mirk_restart!(
            cache, seed, fallback, mesh, mesh_dt, nlprob, sol_nlprob, best, info, true
        )
        return sol_nlprob, ReturnCode.Success, 2 * abstol, retry
    end

    return sol_nlprob, info, error_norm, nothing
end

function mirk_restart!(cache, seed, fallback, mesh, mesh_dt, prob, sol, u, info, zero_seed)
    retry = (;
        mesh, mesh_dt, prob, sol, u = copy(u), info, zero_seed,
        fallback = collect(vec(VectorOfArray(fallback))),
    )
    __expand_cache!(cache)
    foreach(copyto!, cache.y₀.u, seed)
    return retry
end

# A failed solve restarts the refined mesh from zero as a last resort.
function __mirk_zero_seed_allowed(cache, retry)
    retry !== nothing && retry.zero_seed || return false
    (; lb, ub) = cache.prob
    return (lb === nothing || all(<=(0), lb)) && (ub === nothing || all(>=(0), ub))
end

function __mirk_retry_candidates(cache, retry)
    candidates = [retry.fallback]
    __mirk_zero_seed_allowed(cache, retry) && push!(candidates, zero(retry.fallback))
    return candidates
end

# Constructing the Nonlinear Problem
function __construct_problem(
        cache::MIRKCache{iip}, y::AbstractVector, y₀::AbstractVectorOfArray,
        fallback::Union{Nothing, AbstractVector} = nothing
    ) where {iip}
    constraint = (!isnothing(cache.prob.f.inequality)) ||
        (!isnothing(cache.prob.f.equality)) ||
        (!isnothing(cache.prob.lb)) ||
        (!isnothing(cache.prob.ub))
    return __construct_problem(cache, y, y₀, Val(constraint), fallback)
end

function __construct_problem(
        cache::MIRKCache{iip}, y::AbstractVector,
        y₀::AbstractVectorOfArray, constraint::Val{constrained}, fallback
    ) where {iip, constrained}
    pt = cache.problem_type
    (; jac_alg) = cache.alg

    eval_sol = EvalSol(__restructure_sol(y₀.u, cache.in_size), cache.mesh, cache)

    trait = __cache_trait(jac_alg)

    loss_bc = if iip
        @closure (
            du,
            u,
            p,
        ) -> __mirk_loss_bc!(du, u, p, pt, cache.bc, cache.y, cache.mesh, cache, trait)
    else
        @closure (
            u, p,
        ) -> __mirk_loss_bc(u, p, pt, cache.bc, cache.y, cache.mesh, cache, trait)
    end

    loss_collocation = if iip
        @closure (
            du,
            u,
            p,
        ) -> __mirk_loss_collocation!(
            du, u, p, cache.y, cache.mesh, cache.residual, cache, trait, constraint
        )
    else
        @closure (
            u,
            p,
        ) -> __mirk_loss_collocation(
            u, p, cache.y, cache.mesh, cache.residual, cache, trait
        )
    end

    loss = if iip
        @closure (
            du,
            u,
            p,
        ) -> __mirk_loss!(
            du, u, p, cache.y, pt, cache.bc, cache.residual,
            cache.mesh, cache, eval_sol, trait, constraint
        )
    else
        @closure (
            u,
            p,
        ) -> __mirk_loss(
            u, p, cache.y, pt, cache.bc, cache.mesh, cache, eval_sol, trait
        )
    end

    if !isnothing(cache.alg.optimize)
        loss = @closure (
            du,
            u,
            p,
        ) -> __mirk_loss!(
            du, u, p, cache.y, pt, cache.bc, cache.residual,
            cache.bcresid_prototype, cache.mesh, cache, eval_sol, trait, constraint
        )
    end

    if fallback !== nothing
        nstate = constrained ? length(cache.f_prototype) : cache.M
        nres = length(cache.bcresid_prototype) + nstate * (length(cache.mesh) - 1)
        __select_collocation_restart!(cache, loss, y, nres, fallback) || return nothing
    end
    return __construct_problem(cache, y, loss_bc, loss_collocation, loss, pt, constraint)
end

@views function __mirk_loss!(
        resid, u, p, y, pt::StandardBVProblem, bc!::BC, residual, mesh,
        cache, eval_sol, trait::DiffCacheNeeded, constraint
    ) where {BC}
    y_ = recursive_unflatten!(y, u)
    resids = [get_tmp(r, u) for r in residual]
    Φ!(resids[2:end], cache, y_, u, trait, constraint)
    eval_sol = update_eval_sol!(eval_sol, y_, cache)
    eval_bc_residual!(resids[1], pt, bc!, eval_sol, p, mesh)
    recursive_flatten!(resid, resids)
    return nothing
end

@views function __mirk_loss!(
        resid, u, p, y, pt::StandardBVProblem, bc!::BC, residual, mesh,
        cache, eval_sol, trait::NoDiffCacheNeeded, constraint
    ) where {BC}
    y_ = recursive_unflatten!(y, u)
    Φ!(residual[2:end], cache, y_, u, trait, constraint)
    eval_sol = update_eval_sol!(eval_sol, y_, cache)
    eval_bc_residual!(residual[1], pt, bc!, eval_sol, p, mesh)
    recursive_flatten!(resid, residual)
    return nothing
end

# loss function for optimization based solvers
@views function __mirk_loss!(
        resid, u, p, y, pt::StandardBVProblem, bc!::BC, residual,
        bcresid_prototype, mesh, cache, _, trait, constraint
    ) where {BC}
    bcresid = length(bcresid_prototype)
    __mirk_loss_bc!(resid[1:bcresid], u, p, pt, bc!, y, mesh, cache, trait)
    __mirk_loss_collocation!(
        resid[(bcresid + 1):end], u, p, y, mesh, residual, cache, trait, constraint
    )
    return nothing
end

@views function __mirk_loss!(
        resid, u, p, y, pt::TwoPointBVProblem, bc!::Tuple{BC1, BC2}, residual,
        mesh, cache, _, trait::DiffCacheNeeded, constraint
    ) where {BC1, BC2}
    y_ = recursive_unflatten!(y, u)
    resids = [get_tmp(r, u) for r in residual]
    Φ!(resids[2:end], cache, y_, u, trait, constraint)
    resida = resids[1][1:prod(cache.resid_size[1])]
    residb = resids[1][(prod(cache.resid_size[1]) + 1):end]
    eval_bc_residual!((resida, residb), pt, bc!, y_, p, mesh)
    recursive_flatten_twopoint!(resid, resids, cache.resid_size)
    return nothing
end

@views function __mirk_loss!(
        resid, u, p, y, pt::TwoPointBVProblem, bc!::Tuple{BC1, BC2}, residual,
        mesh, cache, _, trait::NoDiffCacheNeeded, constraint
    ) where {BC1, BC2}
    y_ = recursive_unflatten!(y, u)
    Φ!(residual[2:end], cache, y_, u, trait, constraint)
    resida = residual[1][1:prod(cache.resid_size[1])]
    residb = residual[1][(prod(cache.resid_size[1]) + 1):end]
    eval_bc_residual!((resida, residb), pt, bc!, y_, p, mesh)
    recursive_flatten_twopoint!(resid, residual, cache.resid_size)
    return nothing
end

# loss function for optimization based solvers
@views function __mirk_loss!(
        resid, u, p, y, pt::TwoPointBVProblem, bc!::Tuple{BC1, BC2}, residual,
        bcresid_prototype, mesh, cache, _, trait, constraint
    ) where {BC1, BC2}
    __mirk_loss!(resid, u, p, y, pt, bc!, residual, mesh, cache, nothing, trait, constraint)
    return nothing
end

@views function __mirk_loss(
        u, p, y, pt::StandardBVProblem, bc::BC, mesh, cache, eval_sol, trait
    ) where {BC}
    y_ = recursive_unflatten!(y, u)
    resid_co = Φ(cache, y_, u, trait)
    eval_sol = update_eval_sol!(eval_sol, y_, cache)
    resid_bc = eval_bc_residual(pt, bc, eval_sol, p, mesh)
    return vcat(resid_bc, mapreduce(vec, vcat, resid_co))
end

@views function __mirk_loss(
        u, p, y, pt::TwoPointBVProblem, bc::Tuple{BC1, BC2},
        mesh, cache, _, trait
    ) where {BC1, BC2}
    y_ = recursive_unflatten!(y, u)
    resid_co = Φ(cache, y_, u, trait)
    resid_bca, resid_bcb = eval_bc_residual(pt, bc, y_, p, mesh)
    return vcat(resid_bca, mapreduce(vec, vcat, resid_co), resid_bcb)
end

@views function __mirk_loss_bc!(
        resid, u, p, pt, bc!::BC, y, mesh, cache::MIRKCache, trait
    ) where {BC}
    y_ = recursive_unflatten!(y, u)
    soly_ = EvalSol(__restructure_sol(y_, cache.in_size), mesh, cache)
    eval_bc_residual!(resid, pt, bc!, soly_, p, mesh)
    return nothing
end

@views function __mirk_loss_bc(
        u, p, pt, bc!::BC, y, mesh, cache::MIRKCache, trait
    ) where {BC}
    y_ = recursive_unflatten!(y, u)
    soly_ = EvalSol(__restructure_sol(y_, cache.in_size), mesh, cache)
    return eval_bc_residual(pt, bc!, soly_, p, mesh)
end

@views function __mirk_loss_collocation!(
        resid, u, p, y, mesh, residual, cache, trait::DiffCacheNeeded, constraint
    )
    y_ = recursive_unflatten!(y, u)
    resids = [get_tmp(r, u) for r in residual[2:end]]
    Φ!(resids, cache, y_, u, trait, constraint)
    recursive_flatten!(resid, resids)
    return nothing
end

@views function __mirk_loss_collocation!(
        resid, u, p, y, mesh, residual, cache, trait::NoDiffCacheNeeded, constraint
    )
    y_ = recursive_unflatten!(y, u)
    resids = [r for r in residual[2:end]]
    Φ!(resids, cache, y_, u, trait, constraint)
    recursive_flatten!(resid, resids)
    return nothing
end

@views function __mirk_loss_collocation(u, p, y, mesh, residual, cache, trait)
    y_ = recursive_unflatten!(y, u)
    resids = Φ(cache, y_, u, trait)
    return mapreduce(vec, vcat, resids)
end

function __construct_problem(
        cache::MIRKCache{iip, T, UB, DC, tune_parameters}, y, loss_bc::BC, loss_collocation::C, loss::LF,
        ::StandardBVProblem, constraint::Val{true}
    ) where {iip, T, UB, DC, tune_parameters, BC, C, LF}
    (; jac_alg) = cache.alg
    (; f_prototype, bcresid_prototype, prob) = cache
    (; bc_diffmode) = jac_alg
    N = length(cache.mesh)

    resid_bc = bcresid_prototype
    L = length(resid_bc)
    L_f_prototype = length(f_prototype)
    resid_collocation = safe_similar(y, L_f_prototype * (N - 1))

    cache_bc = if iip
        DI.prepare_jacobian(
            loss_bc, resid_bc, bc_diffmode, y, Constant(cache.p); strict = Val(false)
        )
    else
        DI.prepare_jacobian(
            loss_bc, bc_diffmode, y, Constant(cache.p); strict = Val(false)
        )
    end

    sparse_jacobian_prototype = __generate_control_jacobian_prototype(
        cache, cache.problem_type, y, cache.M, N, L_f_prototype
    )
    nonbc_diffmode = AutoSparse(
        get_dense_ad(jac_alg.nonbc_diffmode),
        sparsity_detector = ADTypes.KnownJacobianSparsityDetector(sparse_jacobian_prototype),
        coloring_algorithm = __default_coloring_algorithm(jac_alg.nonbc_diffmode)
    )
    cache_collocation = if iip
        DI.prepare_jacobian(
            loss_collocation, resid_collocation, nonbc_diffmode, y, Constant(cache.p);
            strict = Val(false)
        )
    else
        DI.prepare_jacobian(
            loss_collocation, nonbc_diffmode, y, Constant(cache.p); strict = Val(false)
        )
    end

    J_bc = if iip
        DI.jacobian(loss_bc, resid_bc, cache_bc, bc_diffmode, y, Constant(cache.p))
    else
        DI.jacobian(loss_bc, cache_bc, bc_diffmode, y, Constant(cache.p))
    end
    J_c = if iip
        DI.jacobian(
            loss_collocation, resid_collocation, cache_collocation,
            nonbc_diffmode, y, Constant(cache.p)
        )
    else
        DI.jacobian(
            loss_collocation, cache_collocation, nonbc_diffmode, y, Constant(cache.p)
        )
    end
    jac_prototype = vcat(J_bc, J_c)

    jac = if iip
        @closure (
            J,
            u,
            p,
        ) -> __mirk_mpoint_jacobian!(
            J, J_c, u, bc_diffmode, nonbc_diffmode, cache_bc, cache_collocation,
            loss_bc, loss_collocation, resid_bc, resid_collocation, L, cache.p
        )
    else
        @closure (
            u,
            p,
        ) -> __mirk_mpoint_jacobian(
            jac_prototype, J_c, u, bc_diffmode, nonbc_diffmode, cache_bc,
            cache_collocation, loss_bc, loss_collocation, L, cache.p
        )
    end

    cost_fun = __build_cost(
        prob.f.cost, cache, cache.mesh, cache.M;
        tune_parameters, cache.p
    )

    resid_prototype = vcat(resid_bc, resid_collocation)
    return __construct_internal_problem(
        prob, cache.problem_type, cache.alg, loss, jac, jac_prototype, resid_prototype,
        bcresid_prototype, f_prototype, y, cache.p, cache.M, N, cost_fun
    )
end

# Dispatch for problems with constraints
function __construct_problem(
        cache::MIRKCache{iip, T, UB, DC, tune_parameters}, y, loss_bc::BC, loss_collocation::C, loss::LF,
        ::StandardBVProblem, constraint::Val{false}
    ) where {iip, T, UB, DC, tune_parameters, BC, C, LF}
    (; jac_alg) = cache.alg
    (; f_prototype, bcresid_prototype, prob) = cache
    (; bc_diffmode) = jac_alg
    N = length(cache.mesh)

    resid_bc = bcresid_prototype
    L = length(resid_bc)
    resid_collocation = safe_similar(y, cache.M * (N - 1))
    resid_prototype = vcat(resid_bc, resid_collocation)

    cache_bc = if iip
        DI.prepare_jacobian(
            loss_bc, resid_bc, bc_diffmode, y, Constant(cache.p); strict = Val(false)
        )
    else
        DI.prepare_jacobian(
            loss_bc, bc_diffmode, y, Constant(cache.p); strict = Val(false)
        )
    end

    nonbc_diffmode = if jac_alg.nonbc_diffmode isa AutoSparse
        if L < cache.M
            # For underdetermined problems we use sparse since we don't have banded qr
            J_full_band = nothing
            sparse_jacobian_prototype = __generate_sparse_jacobian_prototype(
                cache, cache.problem_type, y, y, cache.M, N
            )
        else
            J_full_band = BandedMatrix(
                Ones{eltype(y)}(L + cache.M * (N - 1), cache.M * N),
                (L + 1, cache.M + max(cache.M - L, 0))
            )
            sparse_jacobian_prototype = __generate_sparse_jacobian_prototype(
                cache, cache.problem_type, y, y, cache.M, N
            )
        end
        AutoSparse(
            get_dense_ad(jac_alg.nonbc_diffmode);
            sparsity_detector = ADTypes.KnownJacobianSparsityDetector(sparse_jacobian_prototype),
            coloring_algorithm = __default_coloring_algorithm(jac_alg.nonbc_diffmode)
        )
    else
        J_full_band = nothing
        jac_alg.nonbc_diffmode
    end

    cache_collocation = if iip
        DI.prepare_jacobian(
            loss_collocation, resid_collocation, nonbc_diffmode, y, Constant(cache.p);
            strict = Val(false)
        )
    else
        DI.prepare_jacobian(
            loss_collocation, nonbc_diffmode, y, Constant(cache.p); strict = Val(false)
        )
    end

    J_bc = if iip
        DI.jacobian(loss_bc, resid_bc, cache_bc, bc_diffmode, y, Constant(cache.p))
    else
        DI.jacobian(loss_bc, cache_bc, bc_diffmode, y, Constant(cache.p))
    end
    J_c = if iip
        DI.jacobian(
            loss_collocation, resid_collocation, cache_collocation,
            nonbc_diffmode, y, Constant(cache.p)
        )
    else
        DI.jacobian(
            loss_collocation, cache_collocation, nonbc_diffmode, y, Constant(cache.p)
        )
    end

    if J_full_band === nothing
        jac_prototype = vcat(J_bc, J_c)
    else
        jac_prototype = AlmostBandedMatrix{eltype(cache)}(J_full_band, J_bc)
    end

    jac = if iip
        @closure (
            J,
            u,
            p,
        ) -> __mirk_mpoint_jacobian!(
            J, J_c, u, bc_diffmode, nonbc_diffmode, cache_bc, cache_collocation,
            loss_bc, loss_collocation, resid_bc, resid_collocation, L, cache.p
        )
    else
        @closure (
            u,
            p,
        ) -> __mirk_mpoint_jacobian(
            jac_prototype, J_c, u, bc_diffmode, nonbc_diffmode, cache_bc,
            cache_collocation, loss_bc, loss_collocation, L, cache.p
        )
    end

    cost_fun = __build_cost(
        prob.f.cost, cache, cache.mesh, cache.M;
        tune_parameters, cache.p
    )

    return __construct_internal_problem(
        prob, cache.problem_type, cache.alg, loss, jac, jac_prototype, resid_prototype,
        bcresid_prototype, f_prototype, y, cache.p, cache.M, N, cost_fun
    )
end

function __mirk_mpoint_jacobian!(
        J, _, x, bc_diffmode, nonbc_diffmode, bc_diffcache, nonbc_diffcache, loss_bc::BC,
        loss_collocation::C, resid_bc, resid_collocation, L::Int, p
    ) where {BC, C}
    DI.jacobian!(
        loss_bc, resid_bc, @view(J[1:L, :]), bc_diffcache, bc_diffmode, x, Constant(p)
    )
    DI.jacobian!(
        loss_collocation, resid_collocation, @view(J[(L + 1):end, :]),
        nonbc_diffcache, nonbc_diffmode, x, Constant(p)
    )
    return nothing
end

function __mirk_mpoint_jacobian!(
        J::AlmostBandedMatrix, J_c, x, bc_diffmode, nonbc_diffmode,
        bc_diffcache, nonbc_diffcache, loss_bc::BC, loss_collocation::C,
        resid_bc, resid_collocation, L::Int, p
    ) where {BC, C}
    J_bc = fillpart(J)
    DI.jacobian!(
        loss_collocation, resid_collocation, J_c,
        nonbc_diffcache, nonbc_diffmode, x, Constant(p)
    )
    DI.jacobian!(loss_bc, resid_bc, J_bc, bc_diffcache, bc_diffmode, x, Constant(p))
    exclusive_bandpart(J) .= J_c
    finish_part_setindex!(J)
    return nothing
end

function __mirk_mpoint_jacobian(
        J, _, x, bc_diffmode, nonbc_diffmode, bc_diffcache, nonbc_diffcache,
        loss_bc::BC, loss_collocation::C, L::Int, p
    ) where {BC, C}
    DI.jacobian!(loss_bc, @view(J[1:L, :]), bc_diffcache, bc_diffmode, x, Constant(p))
    DI.jacobian!(
        loss_collocation, @view(J[(L + 1):end, :]),
        nonbc_diffcache, nonbc_diffmode, x, Constant(p)
    )
    return J
end

function __mirk_mpoint_jacobian(
        J::AlmostBandedMatrix, J_c, x, bc_diffmode, nonbc_diffmode, bc_diffcache,
        nonbc_diffcache, loss_bc::BC, loss_collocation::C, L::Int, p
    ) where {BC, C}
    J_bc = fillpart(J)
    DI.jacobian!(loss_bc, J_bc, bc_diffcache, bc_diffmode, x, Constant(p))
    DI.jacobian!(loss_collocation, J_c, nonbc_diffcache, nonbc_diffmode, x, Constant(p))
    exclusive_bandpart(J) .= J_c
    finish_part_setindex!(J)
    return J
end

function __construct_problem(
        cache::MIRKCache{iip, T, UB, DC, tune_parameters}, y, loss_bc::BC, loss_collocation::C, loss::LF,
        ::TwoPointBVProblem, constraint::Val{true}
    ) where {iip, T, UB, DC, tune_parameters, BC, C, LF}
    (; jac_alg) = cache.alg
    (; f_prototype, bcresid_prototype, prob) = cache
    N = length(cache.mesh)
    L_f_prototype = length(f_prototype)

    resid = vcat(
        @view(bcresid_prototype[1:prod(cache.resid_size[1])]),
        safe_similar(y, L_f_prototype * (N - 1)),
        @view(bcresid_prototype[(prod(cache.resid_size[1]) + 1):end])
    )

    diffmode = if jac_alg.diffmode isa AutoSparse
        L_a = prod(cache.resid_size[1])
        sparse_jacobian_prototype = __generate_control_jacobian_prototype(
            cache, cache.problem_type, y, cache.M, N, L_f_prototype,
            L_a, length(bcresid_prototype) - L_a
        )
        AutoSparse(
            get_dense_ad(jac_alg.diffmode);
            sparsity_detector = ADTypes.KnownJacobianSparsityDetector(sparse_jacobian_prototype),
            coloring_algorithm = __default_coloring_algorithm(jac_alg.diffmode)
        )
    else
        jac_alg.diffmode
    end

    diffcache = if iip
        DI.prepare_jacobian(
            loss, resid, diffmode, y, Constant(cache.p); strict = Val(false)
        )
    else
        DI.prepare_jacobian(
            loss, diffmode, y, Constant(cache.p); strict = Val(false)
        )
    end

    jac_prototype = if iip
        DI.jacobian(loss, resid, diffcache, diffmode, y, Constant(cache.p))
    else
        DI.jacobian(loss, diffcache, diffmode, y, Constant(cache.p))
    end

    jac = if iip
        @closure (
            J, u, p,
        ) -> __mirk_2point_jacobian!(J, u, diffmode, diffcache, loss, resid, p)
    else
        @closure (
            u, p,
        ) -> __mirk_2point_jacobian(u, jac_prototype, diffmode, diffcache, loss, p)
    end

    cost_fun = __build_cost(
        prob.f.cost, cache, cache.mesh, cache.M;
        tune_parameters, cache.p
    )

    resid_prototype = copy(resid)
    return __construct_internal_problem(
        prob, cache.problem_type, cache.alg, loss, jac, jac_prototype, resid_prototype,
        bcresid_prototype, f_prototype, y, cache.p, cache.M, N, cost_fun
    )
end

function __construct_problem(
        cache::MIRKCache{iip, T, UB, DC, tune_parameters}, y, loss_bc::BC, loss_collocation::C, loss::LF,
        ::TwoPointBVProblem, constraint::Val{false}
    ) where {iip, T, UB, DC, tune_parameters, BC, C, LF}
    (; jac_alg) = cache.alg
    (; f_prototype, bcresid_prototype, prob) = cache
    N = length(cache.mesh)

    resid = vcat(
        @view(bcresid_prototype[1:prod(cache.resid_size[1])]),
        safe_similar(y, cache.M * (N - 1)),
        @view(bcresid_prototype[(prod(cache.resid_size[1]) + 1):end])
    )

    diffmode = if jac_alg.diffmode isa AutoSparse
        sparse_jacobian_prototype = __generate_sparse_jacobian_prototype(
            cache, cache.problem_type,
            @view(bcresid_prototype[1:prod(cache.resid_size[1])]),
            @view(bcresid_prototype[(prod(cache.resid_size[1]) + 1):end]), cache.M, N
        )
        AutoSparse(
            get_dense_ad(jac_alg.diffmode);
            sparsity_detector = ADTypes.KnownJacobianSparsityDetector(sparse_jacobian_prototype),
            coloring_algorithm = __default_coloring_algorithm(jac_alg.diffmode)
        )
    else
        jac_alg.diffmode
    end

    diffcache = if iip
        DI.prepare_jacobian(
            loss, resid, diffmode, y, Constant(cache.p); strict = Val(false)
        )
    else
        DI.prepare_jacobian(
            loss, diffmode, y, Constant(cache.p); strict = Val(false)
        )
    end

    jac_prototype = if iip
        DI.jacobian(loss, resid, diffcache, diffmode, y, Constant(cache.p))
    else
        DI.jacobian(loss, diffcache, diffmode, y, Constant(cache.p))
    end

    jac = if iip
        @closure (
            J, u, p,
        ) -> __mirk_2point_jacobian!(J, u, diffmode, diffcache, loss, resid, p)
    else
        @closure (
            u, p,
        ) -> __mirk_2point_jacobian(u, jac_prototype, diffmode, diffcache, loss, p)
    end

    cost_fun = __build_cost(
        prob.f.cost, cache, cache.mesh, cache.M;
        tune_parameters, cache.p
    )

    resid_prototype = copy(resid)
    return __construct_internal_problem(
        cache.prob, cache.problem_type, cache.alg, loss, jac, jac_prototype,
        resid_prototype, bcresid_prototype, f_prototype, y, cache.p, cache.M, N, cost_fun
    )
end

function __mirk_2point_jacobian!(J, x, diffmode, diffcache, loss_fn::L, resid, p) where {L}
    DI.jacobian!(loss_fn, resid, J, diffcache, diffmode, x, Constant(p))
    return J
end

function __mirk_2point_jacobian(x, J, diffmode, diffcache, loss_fn::L, p) where {L}
    DI.jacobian!(loss_fn, J, diffcache, diffmode, x, Constant(p))
    return J
end
