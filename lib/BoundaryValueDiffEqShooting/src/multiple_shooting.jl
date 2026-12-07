function SciMLBase.__solve(
        prob::BVProblem, _alg::MultipleShooting; abstol = 1.0e-6, odesolve_kwargs = (;),
        nlsolve_kwargs = (; abstol), optimize_kwargs = (; abstol),
        ensemblealg = EnsembleThreads(), verbose = true, kwargs...
    )
    verbose_spec = _process_verbose_param(verbose)

    (; f, tspan) = prob

    if !(ensemblealg isa EnsembleSerial) && !(ensemblealg isa EnsembleThreads)
        throw(ArgumentError("Currently MultipleShooting only supports `EnsembleSerial` and \
                             `EnsembleThreads`!"))
    end

    ig, T, N, Nig, u0 = __extract_problem_details(prob; dt = 0.1 * oneunit(first(tspan)))
    has_initial_guess = _unwrap_val(ig)

    @assert u0 isa AbstractVector "Non-Vector Inputs for Multiple-Shooting hasn't been implemented yet!"

    bcresid_prototype, resid_size = __get_bcresid_prototype(prob, u0)
    iip, bc, u0, u0_size = isinplace(prob), prob.f.bc, deepcopy(u0), size(u0)
    @assert (iip || isnothing(_alg.optimize)) "Out-of-place constraints don't allow optimization solvers "

    __alg = concretize_jacobian_algorithm(_alg, prob)
    alg = if has_initial_guess && Nig != __alg.nshoots
        @SciMLMessage(
            "Initial guess length != `nshoots + 1`! Adapting to `nshoots = $(Nig)`",
            verbose_spec,
            :multiple_shooting_initial_guess
        )
        update_nshoots(__alg, Nig)
    else
        __alg
    end

    nshoots = alg.nshoots

    if prob.problem_type isa TwoPointBVProblem
        resida_len = prod(resid_size[1])
        residb_len = prod(resid_size[2])
        M = resida_len + residb_len
    else
        M = length(bcresid_prototype)
    end

    internal_ode_kwargs = (; kwargs..., odesolve_kwargs...)

    # This gets all the nshoots except the final SingleShooting case
    all_nshoots = __get_all_nshoots(alg.grid_coarsening, nshoots)
    nodes = typeof(first(tspan))[]

    # Lazily builds an ODE integrator whose state element type matches `us`, for
    # AD evaluations that pass tagged states into the loss functions
    odecache_for_states = GeneralLazyBufferCache(
        @closure us -> __multiple_shooting_init_odecache(
            ensemblealg, prob, alg.ode_alg,
            copy(reshape(@view(us[1:N]), u0_size)), maximum(all_nshoots);
            internal_ode_kwargs...
        )
    )
    solve_internal_odes! = @closure (
        resid_nodes,
        us,
        p,
        cur_nshoot,
        nodes,
        odecache,
    ) -> __multiple_shooting_solve_internal_odes!(
        resid_nodes, us, cur_nshoot,
        __multiple_shooting_matching_odecache(odecache, odecache_for_states, us),
        nodes, u0_size, N, ensemblealg, tspan, alg.platform
    )

    ode_cache_loss_fn = __multiple_shooting_init_odecache(
        ensemblealg, prob, alg.ode_alg, u0, maximum(all_nshoots); internal_ode_kwargs...
    )

    initialization_cache = if has_initial_guess
        nothing
    else
        saveat = range(tspan[1], tspan[2]; length = nshoots + 1)
        init_ode_kwargs = (;
            internal_ode_kwargs..., saveat, save_start = true, save_end = true,
            save_everystep = false, save_on = true, save_idxs = nothing,
        )
        __multiple_shooting_init_odecache(EnsembleSerial(), prob, alg.ode_alg, u0, nshoots; init_ode_kwargs...)
    end
    u_at_nodes, initialization_failed = __multiple_shooting_initialize!(
        nodes, prob, alg, ig, nshoots, initialization_cache;
        kwargs..., verbose_spec, odesolve_kwargs...
    )
    original_seed = if has_initial_guess
        mesh = __extract_mesh(prob.u0, tspan..., nshoots)
        values = mesh == nodes ? eachcol(reshape(u_at_nodes, N, :)) :
            __initial_guess_on_mesh(prob.u0, mesh, prob.p).u
        __make_restart_seed(prob, mesh, values)
    else
        __make_restart_seed(prob, collect(tspan), (u0, u0))
    end

    for (i, cur_nshoot) in enumerate(all_nshoots)
        next_nodes, next_u, restart_guess = if i == 1
            nodes, u_at_nodes, initialization_failed ? zero(u_at_nodes) : nothing
        else
            trial_nodes = similar(nodes, cur_nshoot + 1)
            trial_u = __multiple_shooting_initialize!(
                trial_nodes, nodes, u_at_nodes, prob, cur_nshoot, ode_cache_loss_fn, u0
            )
            values = __sample_restart_seed(original_seed, trial_nodes)
            trial_nodes, trial_u, recursive_flatten!(similar(trial_u), values)
        end

        retry_alternate = i == 1 && initialization_failed
        accepted = if prob.problem_type isa TwoPointBVProblem
            __solve_nlproblem!(
                prob.problem_type, alg, bcresid_prototype, next_u, next_nodes,
                cur_nshoot, M, N, resida_len, residb_len, solve_internal_odes!, bc[1],
                bc[2], prob, u0, ode_cache_loss_fn, ensemblealg, internal_ode_kwargs;
                kwargs..., verbose_spec, nlsolve_kwargs, optimize_kwargs, restart_guess,
                retry_alternate
            )
        else
            __solve_nlproblem!(
                prob.problem_type, alg, bcresid_prototype, next_u, next_nodes,
                cur_nshoot, M, N, prod(resid_size), solve_internal_odes!, bc, prob,
                f, u0_size, u0, ode_cache_loss_fn, ensemblealg, internal_ode_kwargs;
                kwargs..., verbose_spec, nlsolve_kwargs, optimize_kwargs, restart_guess,
                retry_alternate
            )
        end
        if accepted
            nodes, u_at_nodes = next_nodes, next_u
        end
    end

    if prob.problem_type isa TwoPointBVProblem
        diffmode_shooting = __get_non_sparse_ad(alg.jac_alg.diffmode)
    else
        diffmode_shooting = __get_non_sparse_ad(alg.jac_alg.bc_diffmode)
    end

    shooting_alg = Shooting(alg.ode_alg, alg.nlsolve, alg.optimize, BVPJacobianAlgorithm(diffmode_shooting))

    single_shooting_prob = remake(prob; u0 = reshape(u_at_nodes[1:N], u0_size))
    return __solve_shooting(
        single_shooting_prob, shooting_alg; odesolve_kwargs,
        nlsolve_kwargs, optimize_kwargs, verbose, restart_guess = u0, kwargs...
    )
end

# TODO: We can save even more memory by hoisting the preallocated caches for the ODEs
# TODO: out of the `__solve_nlproblem!` function and into the `__solve` function.
# TODO: But we can do it another day. Currently the gains here are quite high to justify
# TODO: waiting.

function __solve_nlproblem!(
        ::TwoPointBVProblem, alg::MultipleShooting, bcresid_prototype, u_at_nodes,
        nodes, cur_nshoot::Int, M::Int, N::Int, resida_len::Int, residb_len::Int,
        solve_internal_odes!::S, bca::B1, bcb::B2, prob, u0, ode_cache_loss_fn,
        ensemblealg, internal_ode_kwargs; restart_guess, retry_alternate = false, kwargs...
    ) where {B1, B2, S}
    resid_prototype = vcat(bcresid_prototype[1], similar(u_at_nodes, cur_nshoot * N), bcresid_prototype[2])

    loss_fn = @closure (
        du,
        u,
        p,
    ) -> __multiple_shooting_2point_loss!(
        du, u, p, cur_nshoot, nodes, prob, solve_internal_odes!,
        resida_len, residb_len, N, bca, bcb, ode_cache_loss_fn
    )
    selected, alternate = __select_shooting_restart!(
        prob, alg, loss_fn, resid_prototype, u_at_nodes, M, nodes, restart_guess, internal_ode_kwargs
    )
    selected || return false

    diffmode = if alg.jac_alg.diffmode isa AutoSparse
        sparse_jacobian_prototype = __generate_sparse_jacobian_prototype(
            alg, prob.problem_type, bcresid_prototype, u0, N, cur_nshoot
        )
        AutoSparse(
            get_dense_ad(alg.jac_alg.diffmode),
            sparsity_detector = ADTypes.KnownJacobianSparsityDetector(sparse_jacobian_prototype),
            coloring_algorithm = __default_coloring_algorithm(alg.jac_alg.diffmode)
        )
    else
        alg.jac_alg.diffmode
    end

    function solve_from_seed!(seed_u)
        resid_prototype_cached = similar(resid_prototype)
        jac_cache = DI.prepare_jacobian(
            nothing, resid_prototype_cached, diffmode, seed_u; strict = Val(false)
        )

        ode_cache_jac_fn = __multiple_shooting_init_jacobian_odecache(
            ensemblealg, prob, jac_cache, diffmode, alg.ode_alg,
            cur_nshoot, u0; internal_ode_kwargs...
        )

        loss_fnₚ = @closure (
            du,
            u,
        ) -> __multiple_shooting_2point_loss!(
            du, u, prob.p, cur_nshoot, nodes, prob, solve_internal_odes!,
            resida_len, residb_len, N, bca, bcb, ode_cache_jac_fn
        )
        jac_prototype = DI.jacobian(loss_fnₚ, similar(resid_prototype), jac_cache, diffmode, seed_u)

        jac_fn = @closure (
            J,
            u,
            p,
        ) -> __multiple_shooting_2point_jacobian!(
            J, u, p, jac_cache, loss_fnₚ, diffmode, resid_prototype_cached, alg
        )

        nlprob = __construct_internal_problem(
            prob, prob.problem_type, alg, loss_fn, jac_fn, jac_prototype,
            copy(resid_prototype), copy(seed_u), prob.p, M, length(nodes), nothing, nothing
        )

        return __update_shooting_nodes!(seed_u, nlprob, alg; kwargs...), nlprob
    end

    __solve_with_shooting_alternate!(solve_from_seed!, u_at_nodes, retry_alternate, alternate)
    return true
end

function __solve_nlproblem!(
        ::StandardBVProblem, alg::MultipleShooting, bcresid_prototype,
        u_at_nodes, nodes, cur_nshoot::Int, M::Int, N::Int, resid_len::Int,
        solve_internal_odes!::S, bc::BC, prob, f::F, u0_size, u0, ode_cache_loss_fn,
        ensemblealg, internal_ode_kwargs; restart_guess, retry_alternate = false, kwargs...
    ) where {BC, F, S}
    resid_prototype = vcat(bcresid_prototype, similar(u_at_nodes, cur_nshoot * N))

    loss_fn = @closure (
        du,
        u,
        p,
    ) -> __multiple_shooting_mpoint_loss!(
        du, u, p, cur_nshoot, nodes, prob, solve_internal_odes!, resid_len,
        N, f, bc, u0_size, prob.tspan, alg.ode_alg, u0, ode_cache_loss_fn
    )
    selected, alternate = __select_shooting_restart!(
        prob, alg, loss_fn, resid_prototype, u_at_nodes, M, nodes, restart_guess, internal_ode_kwargs
    )
    selected || return false

    # ODE Part
    nonbc_diffmode = if alg.jac_alg.nonbc_diffmode isa AutoSparse
        sparse_jacobian_prototype = __generate_sparse_jacobian_prototype(
            alg, prob.problem_type, bcresid_prototype, u0, N, cur_nshoot
        )
        AutoSparse(
            get_dense_ad(alg.jac_alg.nonbc_diffmode),
            sparsity_detector = ADTypes.KnownJacobianSparsityDetector(sparse_jacobian_prototype),
            coloring_algorithm = __default_coloring_algorithm(alg.jac_alg.nonbc_diffmode)
        )
    else
        alg.jac_alg.nonbc_diffmode
    end

    # BC Part
    (; bc_diffmode) = alg.jac_alg
    bc_diffmode = if bc_diffmode isa AutoSparse
        get_dense_ad(alg.jac_alg.bc_diffmode)
    else
        bc_diffmode
    end

    function solve_from_seed!(seed_u)
        __resid_nodes = similar(seed_u, cur_nshoot * N)
        resid_nodes = __maybe_allocate_diffcache(
            __resid_nodes, pickchunksize((cur_nshoot + 1) * N), alg.jac_alg.bc_diffmode
        )

        ode_jac_cache = DI.prepare_jacobian(
            nothing, similar(seed_u, cur_nshoot * N),
            nonbc_diffmode, seed_u; strict = Val(false)
        )
        ode_cache_ode_jac_fn = __multiple_shooting_init_jacobian_odecache(
            ensemblealg, prob, ode_jac_cache, nonbc_diffmode,
            alg.ode_alg, cur_nshoot, u0; internal_ode_kwargs...
        )

        bc_jac_cache = DI.prepare_jacobian(
            nothing, similar(bcresid_prototype), bc_diffmode, seed_u; strict = Val(false)
        )
        ode_cache_bc_jac_fn = __multiple_shooting_init_jacobian_odecache(
            ensemblealg, prob, bc_jac_cache, bc_diffmode,
            alg.ode_alg, cur_nshoot, u0; internal_ode_kwargs...
        )

        # Define the functions now
        ode_fn = @closure (
            du,
            u,
        ) -> solve_internal_odes!(du, u, prob.p, cur_nshoot, nodes, ode_cache_ode_jac_fn)
        bc_fn = @closure (
            du,
            u,
        ) -> __multiple_shooting_mpoint_loss_bc!(
            du, u, prob.p, cur_nshoot, nodes, prob, solve_internal_odes!, N,
            f, bc, u0_size, prob.tspan, alg.ode_alg, u0, ode_cache_bc_jac_fn
        )

        jac_prototype_ode = DI.jacobian(
            ode_fn, similar(seed_u, cur_nshoot * N),
            ode_jac_cache, nonbc_diffmode, seed_u
        )
        jac_prototype_bc = DI.jacobian(
            bc_fn, similar(bcresid_prototype), bc_jac_cache, bc_diffmode, seed_u
        )
        jac_prototype = vcat(sparse(jac_prototype_ode), jac_prototype_bc)

        jac_fn = @closure (
            J,
            u,
            p,
        ) -> __multiple_shooting_mpoint_jacobian!(
            J, u, p, similar(bcresid_prototype), resid_nodes, ode_jac_cache, bc_jac_cache,
            ode_fn, bc_fn, nonbc_diffmode, bc_diffmode, N, M, __cache_trait(alg.jac_alg)
        )

        nlprob = __construct_internal_problem(
            prob, prob.problem_type, alg, loss_fn, jac_fn, jac_prototype,
            copy(resid_prototype), copy(seed_u), prob.p, M, length(nodes), nothing, nothing
        )

        return __update_shooting_nodes!(seed_u, nlprob, alg; kwargs...), nlprob
    end

    __solve_with_shooting_alternate!(solve_from_seed!, u_at_nodes, retry_alternate, alternate)
    return true
end

function __solve_with_shooting_alternate!(solve_from_seed!, u_at_nodes, retry_alternate, alternate)
    succeeded, _ = solve_from_seed!(u_at_nodes)
    if !succeeded && retry_alternate && alternate !== nothing
        alt_u = copy(alternate)
        alt_succeeded, nlprob_alt = solve_from_seed!(alt_u)
        if alt_succeeded
            copyto!(u_at_nodes, alt_u)
        else
            best = __best_restart_iterate(nlprob_alt, alt_u, u_at_nodes)
            copyto!(u_at_nodes, best)
        end
    end
    return nothing
end

function __select_shooting_restart!(prob, alg, loss, resid, u_at_nodes, M, nodes, fallback, ode_kwargs)
    # A callback can terminate an interval before its continuity residual is defined.
    fallback === nothing && get(ode_kwargs, :callback, nothing) === nothing && return true, nothing
    jac_prototype = spzeros(eltype(u_at_nodes), length(resid), length(u_at_nodes))
    probe = __construct_internal_problem(
        prob, prob.problem_type, alg, loss, nothing, jac_prototype,
        resid, u_at_nodes, prob.p, M, length(nodes), nothing, nothing
    )
    if fallback === nothing
        return isfinite(__restart_residual_norm(probe, u_at_nodes)), nothing
    end
    fallback_norm = __restart_residual_norm(probe, fallback)
    current_norm = __restart_residual_norm(probe, u_at_nodes)
    if isfinite(fallback_norm) && (!isfinite(current_norm) || fallback_norm < current_norm)
        alternate = isfinite(current_norm) && u_at_nodes != fallback ? copy(u_at_nodes) : nothing
        copyto!(u_at_nodes, fallback)
        __restart_residual_norm(probe, u_at_nodes)
        return true, alternate
    end
    if isfinite(current_norm)
        alternate = isfinite(fallback_norm) && fallback != u_at_nodes ? copy(fallback) : nothing
        return true, alternate
    end
    return false, nothing
end

function __update_shooting_nodes!(
        u_at_nodes, nlprob, alg; verbose_spec, nlsolve_kwargs, optimize_kwargs, kwargs...
    )
    nlsolve_alg = __concrete_solve_algorithm(nlprob, alg.nlsolve, alg.optimize)
    concrete_kw = __concrete_kwargs(alg.nlsolve, alg.optimize, nlsolve_kwargs, optimize_kwargs, verbose_spec)
    sol = __internal_solve(nlprob, nlsolve_alg; concrete_kw..., kwargs...)
    resid = hasproperty(sol, :resid) ? sol.resid : nothing
    finite_result = all(isfinite, sol.u) && (resid === nothing || all(isfinite, resid))
    if finite_result
        best = SciMLBase.successful_retcode(sol) ? sol.u :
            __best_restart_iterate(nlprob, u_at_nodes, sol.u)
        copyto!(u_at_nodes, best)
    end
    return finite_result && SciMLBase.successful_retcode(sol)
end

function __multiple_shooting_init_odecache(
        ::EnsembleSerial, prob, alg, u0, nshoots; kwargs...
    )
    odeprob = ODEProblem{isinplace(prob)}(prob.f, u0, prob.tspan, prob.p)
    return SciMLBase.__init(odeprob, alg; kwargs...)
end

function __multiple_shooting_init_odecache(
        ::EnsembleThreads, prob, alg, u0, nshoots; kwargs...
    )
    odeprob = ODEProblem{isinplace(prob)}(prob.f, u0, prob.tspan, prob.p)
    return [SciMLBase.__init(odeprob, alg; kwargs...) for _ in 1:nshoots]
end

function __multiple_shooting_init_jacobian_odecache(
        ensemblealg, prob, jac_cache, diffmode, alg, nshoots, u; kwargs...
    )
    return __multiple_shooting_init_jacobian_odecache(
        ensemblealg, prob, jac_cache, __cache_trait(diffmode),
        diffmode, alg, nshoots, u; kwargs...
    )
end

function __multiple_shooting_init_jacobian_odecache(
        ensemblealg, prob, jac_cache, ::NoDiffCacheNeeded,
        diffmode, alg, nshoots, u; kwargs...
    )
    return __multiple_shooting_init_odecache(ensemblealg, prob, alg, u, nshoots; kwargs...)
end

function __multiple_shooting_init_jacobian_odecache(
        ensemblealg, prob, jac_cache, ::DiffCacheNeeded,
        diffmode, alg, nshoots, u; kwargs...
    )
    T_dual = eltype(overloaded_input_type(jac_cache))
    xduals = zeros(T_dual, size(u))
    return __multiple_shooting_init_odecache(
        ensemblealg, prob, alg, xduals, nshoots; kwargs...
    )
end

function __multiple_shooting_matching_odecache(odecache, odecache_for_states, us)
    cache = odecache isa Vector ? first(odecache) : odecache
    return eltype(cache.u) === eltype(us) ? odecache : odecache_for_states[us]
end

# Not using `EnsembleProblem` since it is hard to initialize the cache and stuff
function __multiple_shooting_solve_internal_odes!(
        resid_nodes, us, cur_nshoots::Int, odecache,
        nodes, u0_size, N::Int, ::EnsembleSerial, tspan, platform
    )
    ts_ = Vector{Vector{typeof(first(tspan))}}(undef, cur_nshoots)
    us_ = Vector{Vector{typeof(us)}}(undef, cur_nshoots)

    for i in 1:cur_nshoots
        SciMLBase.reinit!(
            odecache, reshape(@view(us[((i - 1) * N + 1):(i * N)]), u0_size);
            t0 = nodes[i], tf = nodes[i + 1]
        )
        sol = solve!(odecache)
        us_[i] = deepcopy(sol.u)
        ts_[i] = deepcopy(sol.t)
        __shooting_continuity!(
            @view(resid_nodes[((i - 1) * N + 1):(i * N)]),
            @view(us[(i * N + 1):((i + 1) * N)]), odecache, sol, nodes[i + 1]
        )
    end

    return reduce(vcat, us_), reduce(vcat, ts_)
end

function __shooting_continuity!(resid, u_next, cache, sol, endpoint)
    if __shooting_reached_end(cache, sol, endpoint)
        resid .= u_next .- vec(cache.u)
    else
        fill!(resid, Inf)
    end
    return nothing
end

# Each work item owns `odecaches[i]` and writes only to `us_[i]`, `ts_[i]` and the
# `resid_nodes` block of interval `i`.
@kernel function __ms_solve_internal_odes_kernel!(
        resid_nodes, us_, ts_, us, odecaches, nodes, u0_size, N
    )
    i = @index(Global, Linear)
    cache = odecaches[i]
    SciMLBase.reinit!(
        cache, reshape(view(us, ((i - 1) * N + 1):(i * N)), u0_size);
        t0 = nodes[i], tf = nodes[i + 1]
    )
    sol = solve!(cache)
    us_[i] = deepcopy(sol.u)
    ts_[i] = deepcopy(sol.t)
    __shooting_continuity!(
        view(resid_nodes, ((i - 1) * N + 1):(i * N)),
        view(us, (i * N + 1):((i + 1) * N)), cache, sol, nodes[i + 1]
    )
end

function __multiple_shooting_solve_internal_odes!(
        resid_nodes, us, cur_nshoots::Int, odecache::Vector,
        nodes, u0_size, N::Int, ::EnsembleThreads, tspan, platform
    )
    ts_ = Vector{Vector{typeof(first(tspan))}}(undef, cur_nshoots)
    us_ = Vector{Vector{typeof(us)}}(undef, cur_nshoots)

    kernel! = __ms_solve_internal_odes_kernel!(platform)
    kernel!(
        resid_nodes, us_, ts_, us, odecache, nodes, u0_size, N;
        ndrange = cur_nshoots
    )
    synchronize(platform)

    return reduce(vcat, us_), reduce(vcat, ts_)
end

function __multiple_shooting_2point_jacobian!(
        J, us, p, jac_cache, loss_fn::F, diffmode, resid, alg::MultipleShooting
    ) where {F}
    DI.jacobian!(loss_fn, resid, J, jac_cache, diffmode, us)
    return nothing
end

function __multiple_shooting_mpoint_jacobian!(
        J, us, p, resid_bc, resid_nodes, ode_jac_cache, bc_jac_cache, ode_fn::F1, bc_fn::F2,
        nonbc_diffmode, bc_diffmode, N::Int, M::Int, ::DiffCacheNeeded
    ) where {F1, F2}
    J_bc = @view(J[1:M, :])
    J_c = @view(J[(M + 1):end, :])

    DI.jacobian!(ode_fn, resid_nodes.du, J_c, ode_jac_cache, nonbc_diffmode, us)
    DI.jacobian!(bc_fn, resid_bc, J_bc, bc_jac_cache, bc_diffmode, us)

    return nothing
end
function __multiple_shooting_mpoint_jacobian!(
        J, us, p, resid_bc, resid_nodes, ode_jac_cache, bc_jac_cache, ode_fn::F1, bc_fn::F2,
        nonbc_diffmode, bc_diffmode, N::Int, M::Int, ::NoDiffCacheNeeded
    ) where {F1, F2}
    J_bc = @view(J[1:M, :])
    J_c = @view(J[(M + 1):end, :])

    DI.jacobian!(ode_fn, resid_nodes, J_c, ode_jac_cache, nonbc_diffmode, us)
    DI.jacobian!(bc_fn, resid_bc, J_bc, bc_jac_cache, bc_diffmode, us)

    return nothing
end

@views function __multiple_shooting_2point_loss!(
        resid, us, p, cur_nshoots::Int, nodes, prob, solve_internal_odes!::S,
        resida_len, residb_len, N, bca::BCA, bcb::BCB, ode_cache
    ) where {S, BCA, BCB}
    resid_ = resid[(resida_len + 1):(end - residb_len)]
    solve_internal_odes!(resid_, us, p, cur_nshoots, nodes, ode_cache)

    resid_bc_a = resid[1:resida_len]
    resid_bc_b = resid[(end - residb_len + 1):end]

    ua = us[1:N]
    ub = us[(end - N + 1):end]

    if isinplace(prob)
        bca(resid_bc_a, ua, p)
        bcb(resid_bc_b, ub, p)
    else
        resid_bc_a .= bca(ua, p)
        resid_bc_b .= bcb(ub, p)
    end

    return nothing
end

@views function __multiple_shooting_mpoint_loss_bc!(
        resid_bc, us, p, cur_nshoots::Int, nodes, prob, solve_internal_odes!::S,
        N, f::F, bc::BC, u0_size, tspan, ode_alg, u0, ode_cache
    ) where {S, F, BC}
    iip = isinplace(prob)
    _resid_nodes = similar(us, cur_nshoots * N)

    # NOTE: We need to recompute this to correctly propagate the dual numbers / gradients
    _us, _ts = solve_internal_odes!(_resid_nodes, us, p, cur_nshoots, nodes, ode_cache)
    if !all(isfinite, _resid_nodes)
        fill!(resid_bc, Inf)
        return nothing
    end

    odeprob = ODEProblem{iip}(f, u0, tspan, p)
    total_solution = SciMLBase.build_solution(odeprob, ode_alg, _ts, _us)

    if iip
        eval_bc_residual!(resid_bc, StandardBVProblem(), bc, total_solution, p)
    else
        resid_bc .= eval_bc_residual(StandardBVProblem(), bc, total_solution, p)
    end

    return nothing
end

@views function __multiple_shooting_mpoint_loss!(
        resid, us, p, cur_nshoots::Int, nodes, prob, solve_internal_odes!::S, resid_len,
        N, f::F, bc::BC, u0_size, tspan, ode_alg, u0, ode_cache
    ) where {S, F, BC}
    iip = isinplace(prob)
    resid_bc = resid[1:resid_len]
    resid_nodes = resid[(resid_len + 1):end]

    _us, _ts = solve_internal_odes!(resid_nodes, us, p, cur_nshoots, nodes, ode_cache)
    if !all(isfinite, resid_nodes)
        fill!(resid_bc, Inf)
        return nothing
    end

    odeprob = ODEProblem{iip}(f, u0, tspan, p)
    total_solution = SciMLBase.build_solution(odeprob, ode_alg, _ts, _us)

    if iip
        eval_bc_residual!(resid_bc, StandardBVProblem(), bc, total_solution, p)
    else
        resid_bc .= eval_bc_residual(StandardBVProblem(), bc, total_solution, p)
    end

    return nothing
end

# Problem has initial guess
@views function __multiple_shooting_initialize!(
        nodes, prob, alg, ::Val{true}, nshoots::Int, odecache; kwargs...
    )
    (; u0, tspan, p) = prob

    resize!(nodes, nshoots + 1)
    nodes .= range(tspan[1], tspan[2]; length = nshoots + 1)
    u0_ = __extract_u0(u0, p, tspan[1])
    mesh = __extract_mesh(u0, tspan..., nshoots)
    guess = __initial_guess_on_mesh(u0, mesh, p).u
    if mesh != nodes
        guess = __sample_restart_seed(__make_restart_seed(prob, mesh, guess), nodes)
    end

    N = length(u0_)
    u_at_nodes = similar(u0_, (nshoots + 1) * N)
    recursive_flatten!(u_at_nodes, guess)

    return u_at_nodes, false
end

# No initial guess
@views function __multiple_shooting_initialize!(
        nodes, prob, alg::MultipleShooting, ::Val{false},
        nshoots::Int, odecache_; verbose_spec, kwargs...
    )
    (; f, u0, tspan, p) = prob
    (; ode_alg) = alg

    resize!(nodes, nshoots + 1)
    nodes .= range(tspan[1], tspan[2]; length = nshoots + 1)
    N = length(u0)

    # Ensures type stability in case the parameters are dual numbers
    if !(p isa SciMLBase.NullParameters)
        if !isconcretetype(eltype(p))
            @SciMLMessage(
                "Type inference will fail if eltype(p) is not a concrete type",
                verbose_spec,
                :type_inference
            )
        end
        u_at_nodes = similar(u0, promote_type(eltype(u0), eltype(p)), (nshoots + 1) * N)
    else
        u_at_nodes = similar(u0, (nshoots + 1) * N)
    end

    # Assumes no initial guess for now
    odecache = odecache_ isa Vector ? first(odecache_) : odecache_
    SciMLBase.reinit!(odecache, u0; t0 = tspan[1], tf = tspan[2])
    sol = solve!(odecache)

    reached_end = __shooting_reached_end(odecache, sol, last(tspan))
    if reached_end
        for i in eachindex(nodes)
            u_at_nodes[(i - 1) * N .+ (1:N)] .= vec(sol(nodes[i]))
        end
    else
        @SciMLMessage(
            "ODE initialization failed. Choosing between the supplied initial state and zeros at each shooting node.",
            verbose_spec,
            :initialization
        )
        for i in eachindex(nodes)
            u_at_nodes[(i - 1) * N .+ (1:N)] .= vec(u0)
        end
    end

    return u_at_nodes, !reached_end
end

# Grid coarsening
@views function __multiple_shooting_initialize!(
        nodes, prev_nodes, u_at_nodes_prev, prob, nshoots, odecache_, u0
    )
    (; tspan) = prob
    old_nshoots = length(prev_nodes) - 1
    odecache = odecache_ isa Vector ? first(odecache_) : odecache_

    resize!(nodes, nshoots + 1)
    nodes .= range(tspan[1], tspan[2]; length = nshoots + 1)
    N = length(u0)

    u_at_nodes = similar(u0, N + nshoots * N)
    u_at_nodes[1:N] .= u_at_nodes_prev[1:N]
    u_at_nodes[(end - N + 1):end] .= u_at_nodes_prev[(end - N + 1):end]

    skipsize = old_nshoots / nshoots
    for i in 2:nshoots
        pos = skipsize * (i - 1) + 1
        idxs = (N + (i - 2) * N) .+ (1:N)
        if isinteger(pos)
            # If the current node is also a node of the finer grid
            ind = trunc(Int, pos)
            idxs_prev = (N + (ind - 2) * N .+ (1:N))
            u_at_nodes[idxs] .= u_at_nodes_prev[idxs_prev]
        else
            # TODO: Batch this computation and do it for all points between two nodes
            # TODO: Though it is unlikely that this will be a bottleneck
            # If the current node is not a node of the finer grid simulate from closest
            # previous node and take result from simulation
            fpos = floor(Int, pos)
            r = pos - fpos

            t0 = prev_nodes[fpos]
            tf = prev_nodes[fpos + 1]
            tstop = t0 + r * (tf - t0)

            idxs_prev = (N + (fpos - 2) * N .+ (1:N))
            ustart = u_at_nodes_prev[idxs_prev]

            SciMLBase.reinit!(odecache, ustart; t0, tf = tstop)
            odesol = solve!(odecache)

            if __shooting_reached_end(odecache, odesol, tstop) && all(isfinite, odecache.u)
                u_at_nodes[idxs] .= odecache.u
            else
                uend = u_at_nodes_prev[idxs_prev .+ N]
                u_at_nodes[idxs] .= (1 - r) .* ustart .+ r .* uend
            end
        end
    end

    return u_at_nodes
end

@inline function __get_all_nshoots(g::Bool, nshoots)
    return g ? __get_all_nshoots(Base.Fix2(÷, 2), nshoots) : [nshoots]
end
@inline function __get_all_nshoots(g, nshoots)
    first(g) == nshoots && return g
    return vcat(nshoots, g)
end
@inline function __get_all_nshoots(update_fn::G, nshoots) where {G <: Function}
    nshoots_vec = Int[nshoots]
    next = update_fn(nshoots)
    while next > 1
        push!(nshoots_vec, next)
        next = update_fn(last(nshoots_vec))
    end
    @assert !(1 in nshoots_vec)
    return nshoots_vec
end
