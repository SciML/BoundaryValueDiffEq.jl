@concrete struct FIRKCacheNested{iip, T, diffcache, tune_parameters} <:
    AbstractBoundaryValueDiffEqCache
    order::Int                 # The order of FIRK method
    stage::Int                 # The state of FIRK method
    M::Int                     # The number of equations
    in_size
    f
    mass_matrix
    algebraic_indices
    bc
    prob                       # BVProblem
    problem_type               # StandardBVProblem
    p                          # Parameters
    alg                        # FIRK methods
    TU                         # FIRK Tableau
    ITU                        # FIRK Interpolation Tableau
    f_prototype
    bcresid_prototype
    # Everything below gets resized in adaptive methods
    mesh                       # Discrete mesh
    mesh_dt                    # Step size
    k_discrete                 # Stage information associated with the discrete Runge-Kutta method
    y
    y₀
    residual
    # Scratch caches used outside collocation are never resized
    fᵢ_cache
    fᵢ₂_cache
    # One scratch cache per mesh interval, so backend work items do not alias
    collocation_cache
    defect
    nest_prob
    resid_size
    singular_term
    nlsolve_kwargs
    optimize_kwargs
    kwargs
    verbose
    restart_guess
end

Base.eltype(::FIRKCacheNested{iip, T}) where {iip, T} = T

@concrete struct FIRKCacheExpand{iip, T, diffcache, tune_parameters} <:
    AbstractBoundaryValueDiffEqCache
    order::Int                 # The order of FIRK method
    stage::Int                 # The state of FIRK method
    M::Int                     # The number of equations
    in_size
    f
    mass_matrix
    algebraic_indices
    bc
    prob                       # BVProblem
    problem_type               # StandardBVProblem
    p                          # Parameters
    alg                        # FIRK methods
    TU                         # FIRK Tableau
    ITU                        # FIRK Interpolation Tableau
    f_prototype
    bcresid_prototype
    # Everything below gets resized in adaptive methods
    mesh                       # Discrete mesh
    mesh_dt                    # Step size
    k_discrete                 # Stage information associated with the discrete Runge-Kutta method
    y
    y₀
    residual
    # Scratch caches used outside collocation are never resized
    fᵢ_cache
    fᵢ₂_cache
    # One scratch cache per mesh interval, so backend work items do not alias
    collocation_cache
    defect
    resid_size
    singular_term
    nlsolve_kwargs
    optimize_kwargs
    kwargs
    verbose
    restart_guess
end

Base.eltype(::FIRKCacheExpand{iip, T}) where {iip, T} = T

function extend_y(y, N::Int, stage::Int)
    y_extended = similar(y.u, (N - 1) * (stage + 1) + 1)
    for (i, ctr) in enumerate(2:(stage + 1):((N - 1) * (stage + 1) + 1))
        for j in ctr:(ctr + stage)
            y_extended[j] = copy(y.u[i + 1])
        end
    end
    y_extended[1] = y.u[1]
    return VectorOfArray(y_extended)
end

function shrink_y(y, N, stage)
    y_shrink = similar(y, N)
    for (i, ctr) in enumerate((stage + 2):(stage + 1):((N - 1) * (stage + 1) + 1))
        y_shrink[i + 1] = y[ctr]
    end
    y_shrink[1] = y[1]
    return y_shrink
end

function SciMLBase.__init(
        prob::BVProblem, alg::AbstractFIRK; dt = 0.0, abstol = 1.0e-6, adaptive = true,
        controller = DefectControl(), nlsolve_kwargs = (; abstol),
        optimize_kwargs = (; abstol), verbose = DEFAULT_VERBOSE, kwargs...
    )
    if alg.nested_nlsolve
        return init_nested(
            prob, alg; dt, abstol, adaptive,
            controller, nlsolve_kwargs,
            optimize_kwargs, verbose, kwargs...
        )
    else
        return init_expanded(
            prob, alg; dt, abstol, adaptive,
            controller, nlsolve_kwargs,
            optimize_kwargs, verbose, kwargs...
        )
    end
end

function init_nested(
        prob::BVProblem, alg::AbstractFIRK; dt = 0.0, abstol = 1.0e-6, adaptive = true,
        controller = DefectControl(), nlsolve_kwargs = (; abstol),
        optimize_kwargs = (; abstol), verbose = DEFAULT_VERBOSE, kwargs...
    )
    verbose_spec = _process_verbose_param(verbose)
    @set! alg.jac_alg = concrete_jacobian_algorithm(alg.jac_alg, prob, alg)

    iip = isinplace(prob)
    @assert (iip || isnothing(alg.optimize)) "Out-of-place constraints don't allow optimization solvers "
    if adaptive && isa(alg, FIRKNoAdaptivity)
        error("Algorithm doesn't support adaptivity. Please choose a higher order algorithm.")
    end
    diffcache = __cache_trait(alg.jac_alg)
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
        M,
        Nig,
        u0 = __extract_problem_details(prob; dt, check_positive_dt = true, tune_parameters)
    mesh = __extract_mesh(prob.u0, t₀, t₁, Nig)
    mesh_dt = diff(mesh)

    chunksize = pickchunksize(M * (Nig - 1))
    __alloc = @closure x -> __maybe_allocate_diffcache(vec(x), chunksize, alg.jac_alg)

    fᵢ_cache = __alloc(zero(u0))
    fᵢ₂_cache = vec(zero(u0))
    collocation_cache = [__alloc(zeros(T, M + 2)) for _ in 1:Nig]

    # Don't flatten this here, since we need to expand it later if needed
    y₀ = __initial_guess_on_mesh(prob.u0, mesh, prob.p; tune_parameters)

    y = __alloc.(copy.(y₀.u))
    TU, ITU = constructRK(alg, T)
    stage = alg_stage(alg)
    f_prototype = isnothing(prob.f.f_prototype) ? nothing : __vec(prob.f.f_prototype)
    L_f_prototype = isnothing(f_prototype) ? M : length(f_prototype)

    k_discrete = if !constraint
        [
            __maybe_allocate_diffcache(safe_similar(u0, M, stage), chunksize, alg.jac_alg)
                for _ in 1:Nig
        ]
    else
        [
            __maybe_allocate_diffcache(safe_similar(u0, L_f_prototype, stage), chunksize, alg.jac_alg)
                for _ in 1:Nig
        ]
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
                    [__alloc(__vec(bcresid_prototype))],
                    __alloc.(copy.([f_prototype for _ in 1:length(y₀.u[2:end])]))
                )
            else
                vcat(
                    [__alloc(bcresid_prototype)],
                    __alloc.(copy.([f_prototype for _ in 1:length(y₀.u[2:end])]))
                )
            end
        end
    else
        nothing
    end

    defect = VectorOfArray([safe_similar(u0, ifelse(adaptive, M, 0)) for _ in 1:Nig])

    # Transform the functions to handle non-vector inputs
    bcresid_prototype = __vec(bcresid_prototype)
    f,
        bc = if u0 isa AbstractVector
        if tune_parameters && SciMLStructures.isscimlstructure(prob.p)
            tunable_part, repack, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), prob.p)
            l_parameters = length(tunable_part)
            vecf! = function (du, u, p, t)
                _p = repack(@view(u[(end - l_parameters + 1):end]))
                prob.f(du, u, _p, t)
                return du[(end - l_parameters + 1):end] .= 0
            end
            vecbc! = prob.f.bc
            vecf!, vecbc!
        elseif tune_parameters
            l_parameters = length(prob.p)
            vecf! = function (du, u, p, t)
                prob.f(du, u, @view(u[(end - l_parameters + 1):end]), t)
                return du[(end - l_parameters + 1):end] .= 0
            end
            vecbc! = prob.f.bc
            vecf!, vecbc!
        else
            prob.f, prob.f.bc
        end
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

    # Somewhat arbitrary initialization of K
    K0 = __K0_on_u0(prob, stage; tune_parameters)

    nestprob_p = zeros(T, M + 2)

    algebraic_indices = __get_algebraic_indices(prob.f.mass_matrix)
    __check_dae_adaptivity(algebraic_indices, adaptive)

    if iip
        nestprob = NonlinearProblem((res, K, p) -> FIRK_nlsolve!(res, K, p, f, TU, prob.p, prob.f.mass_matrix), K0, nestprob_p)
    else
        nestprob = NonlinearProblem((K, p) -> FIRK_nlsolve(K, p, f, TU, prob.p, prob.f.mass_matrix), K0, nestprob_p)
    end

    return FIRKCacheNested{iip, T, typeof(diffcache), tune_parameters}(
        alg_order(alg), stage, M, size(u0), f, prob.f.mass_matrix, algebraic_indices, bc, prob_, prob.problem_type, prob.p,
        alg, TU, ITU, f_prototype, bcresid_prototype, mesh, mesh_dt, k_discrete,
        y, y₀, residual, fᵢ_cache, fᵢ₂_cache, collocation_cache, defect, nestprob, resid₁_size, prob.singular_term,
        nlsolve_kwargs, optimize_kwargs, (; abstol, dt, adaptive, controller, kwargs...), verbose_spec,
        adaptive ? __make_restart_seed(prob, mesh, y₀.u; tune_parameters) : nothing
    )
end

function init_expanded(
        prob::BVProblem, alg::AbstractFIRK; dt = 0.0, abstol = 1.0e-6, adaptive = true,
        controller = DefectControl(), nlsolve_kwargs = (; abstol),
        optimize_kwargs = (; abstol), verbose = DEFAULT_VERBOSE, kwargs...
    )
    verbose_spec = _process_verbose_param(verbose)
    @set! alg.jac_alg = concrete_jacobian_algorithm(alg.jac_alg, prob, alg)
    iip = isinplace(prob)
    @assert (iip || isnothing(alg.optimize)) "Out-of-place constraints don't allow optimization solvers "
    if adaptive && isa(alg, FIRKNoAdaptivity)
        error("Algorithm $(alg) doesn't support adaptivity. Please choose a higher order algorithm.")
    end
    diffcache = __cache_trait(alg.jac_alg)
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
        M,
        Nig,
        u0 = __extract_problem_details(prob; dt, check_positive_dt = true, tune_parameters)
    mesh = __extract_mesh(prob.u0, t₀, t₁, Nig)
    mesh_dt = diff(mesh)

    TU, ITU = constructRK(alg, T)
    stage = alg_stage(alg)
    f_prototype = isnothing(prob.f.f_prototype) ? nothing : __vec(prob.f.f_prototype)
    L_f_prototype = isnothing(f_prototype) ? M : length(f_prototype)

    chunksize = pickchunksize(M + M * Nig * (stage + 1))
    __alloc = @closure x -> __maybe_allocate_diffcache(vec(x), chunksize, alg.jac_alg)

    fᵢ_cache = __alloc(zero(u0)) # Runtime dispatch
    fᵢ₂_cache = vec(zero(u0))
    collocation_cache = [__alloc(zero(u0)) for _ in 1:Nig]

    # Don't flatten this here, since we need to expand it later if needed
    _y₀ = __initial_guess_on_mesh(prob.u0, mesh, prob.p; tune_parameters)
    y₀ = extend_y(_y₀, Nig + 1, stage)
    y = __alloc.(copy.(y₀.u)) # Runtime dispatch

    k_discrete = if !constraint
        [
            __maybe_allocate_diffcache(safe_similar(u0, M, stage), chunksize, alg.jac_alg)
                for _ in 1:Nig
        ] # Runtime dispatch
    else
        [
            __maybe_allocate_diffcache(safe_similar(u0, L_f_prototype, stage), chunksize, alg.jac_alg)
                for _ in 1:Nig
        ] # Runtime dispatch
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
                    [__alloc(__vec(bcresid_prototype))],
                    __alloc.(copy.([f_prototype for _ in 1:length(y₀.u[2:end])]))
                )
            else
                vcat(
                    [__alloc(bcresid_prototype)],
                    __alloc.(copy.([f_prototype for _ in 1:length(y₀.u[2:end])]))
                )
            end
        end
    else
        nothing
    end

    defect = VectorOfArray([similar(u0, ifelse(adaptive, M, 0)) for _ in 1:Nig])

    # Transform the functions to handle non-vector inputs
    bcresid_prototype = __vec(bcresid_prototype)
    f,
        bc = if u0 isa AbstractVector
        if tune_parameters && SciMLStructures.isscimlstructure(prob.p)
            tunable_part, repack, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), prob.p)
            l_parameters = length(tunable_part)
            vecf! = function (du, u, p, t)
                _p = repack(@view(u[(end - l_parameters + 1):end]))
                prob.f(du, u, _p, t)
                return du[(end - l_parameters + 1):end] .= 0
            end
            vecbc! = prob.f.bc
            vecf!, vecbc!
        elseif tune_parameters
            l_parameters = length(prob.p)
            vecf! = function (du, u, p, t)
                prob.f(du, u, @view(u[(end - l_parameters + 1):end]), t)
                return du[(end - l_parameters + 1):end] .= 0
            end
            vecbc! = prob.f.bc
            vecf!, vecbc!
        else
            prob.f, prob.f.bc
        end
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
                    ) -> __vec_bc!(r, u, p, first(prob.f.bc)[1], resid₁_size[1], size(u0))
                ),
                @closure (
                    (
                        r, u,
                        p,
                    ) -> __vec_bc!(r, u, p, last(prob.f.bc)[2], resid₁_size[2], size(u0))
                )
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

    return FIRKCacheExpand{iip, T, typeof(diffcache), tune_parameters}(
        alg_order(alg), stage, M, size(u0), f, prob.f.mass_matrix, algebraic_indices, bc, prob_, prob.problem_type, prob.p,
        alg, TU, ITU, f_prototype, bcresid_prototype, mesh, mesh_dt, k_discrete,
        y, y₀, residual, fᵢ_cache, fᵢ₂_cache, collocation_cache, defect, resid₁_size, prob.singular_term, nlsolve_kwargs,
        optimize_kwargs, (; abstol, dt, adaptive, controller, kwargs...), verbose_spec,
        adaptive ? __make_restart_seed(prob, mesh, _y₀.u; tune_parameters) : nothing
    )
end

"""
    __expand_cache!(cache::FIRKCache)

After redistributing or halving the mesh, this function expands the required vectors to
match the length of the new mesh.
"""
function __expand_cache!(cache::FIRKCacheExpand)
    Nₙ = length(cache.mesh)
    __resize!(cache.k_discrete, Nₙ - 1, cache.M, cache.TU)
    __resize!(cache.collocation_cache, Nₙ - 1, cache.M)
    __resize!(cache.y, Nₙ, cache.M, cache.TU)
    __resize!(cache.y₀.u, Nₙ, cache.M, cache.TU)
    __resize!(cache.residual, Nₙ, cache.M, cache.TU)
    __resize!(cache.defect.u, Nₙ - 1, cache.M)
    return cache
end

function __expand_cache!(cache::FIRKCacheNested)
    Nₙ = length(cache.mesh)
    __resize!(cache.k_discrete, Nₙ - 1, cache.M)
    __resize!(cache.collocation_cache, Nₙ - 1, cache.M)
    __resize!(cache.y, Nₙ, cache.M)
    __resize!(cache.y₀.u, Nₙ, cache.M)
    __resize!(cache.residual, Nₙ, cache.M)
    __resize!(cache.defect.u, Nₙ - 1, cache.M)
    return cache
end

function SciMLBase.solve!(
        cache::FIRKCacheExpand{
            iip, T, diffcache, tune_parameters,
        }
    ) where {iip, T, diffcache, tune_parameters}
    (abstol, adaptive, _, _), kwargs = __split_kwargs(; cache.kwargs...)
    info::ReturnCode.T = ReturnCode.Success
    prob = cache.prob
    length_u = cache.in_size

    # We do the first iteration outside the loop to preserve type-stability of the
    # `original` field of the solution
    sol_nlprob, info, defect_norm, retry =
        __perform_firk_iteration(cache, abstol, adaptive, nothing)

    if adaptive
        while SciMLBase.successful_retcode(info) && defect_norm > abstol
            sol_nlprob, info, defect_norm, retry =
                __perform_firk_iteration(cache, abstol, adaptive, retry)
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

    u = shrink_y([reshape(y, length_u) for y in cache.y₀.u], length(cache.mesh), cache.stage)

    interpolation = __build_interpolation(cache, u)

    odesol = SciMLBase.build_solution(
        prob, cache.alg, cache.mesh, u; interp = interpolation, retcode = info
    )
    return __build_solution(prob, odesol, sol_nlprob)
end

function SciMLBase.solve!(
        cache::FIRKCacheNested{
            iip, T, diffcache, tune_parameters,
        }
    ) where {iip, T, diffcache, tune_parameters}
    (abstol, adaptive, _, _), kwargs = __split_kwargs(; cache.kwargs...)
    info::ReturnCode.T = ReturnCode.Success
    prob = cache.prob

    # We do the first iteration outside the loop to preserve type-stability of the
    # `original` field of the solution
    sol_nlprob, info, defect_norm, retry =
        __perform_firk_iteration(cache, abstol, adaptive, nothing)

    if adaptive
        while SciMLBase.successful_retcode(info) && defect_norm > abstol
            sol_nlprob, info, defect_norm, retry =
                __perform_firk_iteration(cache, abstol, adaptive, retry)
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

firk_restart_layout(::FIRKCacheNested, nodes) = nodes

function firk_restart_layout(cache::FIRKCacheExpand, nodes)
    return extend_y(VectorOfArray(nodes), length(nodes), cache.stage).u
end

function firk_restart_guess(cache::FIRKCacheNested, mesh, fine_mesh)
    return __interpolate_restart_guess(mesh, cache.y₀.u, fine_mesh)
end

function firk_restart_guess(cache::FIRKCacheExpand, mesh, fine_mesh)
    nodes = __interpolate_restart_guess(mesh, @view(cache.y₀.u[1:(cache.stage + 1):end]), fine_mesh)
    return firk_refined_stages(cache, mesh, fine_mesh, nodes)
end

function firk_refined_stages(cache::FIRKCacheExpand, mesh, fine_mesh, nodes)
    stage, c = cache.stage, cache.TU.c
    stride = stage + 1
    u = cache.y₀.u
    guess = firk_restart_layout(cache, nodes)
    for i in 1:(length(fine_mesh) - 1)
        h = fine_mesh[i + 1] - fine_mesh[i]
        offset = (i - 1) * stride + 1
        for j in 1:stage
            t = fine_mesh[i] + c[j] * h
            k = interval(mesh, t)
            θ = (t - mesh[k]) / (mesh[k + 1] - mesh[k])
            old_offset = (k - 1) * stride + 1
            old_stages = @view u[(old_offset + 1):(old_offset + stage)]
            guess[offset + j] = only(__interpolate_restart_guess(c, old_stages, (θ,)))
        end
    end
    return guess
end

firk_refined_stages(::FIRKCacheNested, mesh, fine_mesh, nodes) = nodes

function firk_restart!(cache, seed, mesh, mesh_dt, prob, sol, u, info)
    fallback = firk_restart_layout(cache, __sample_restart_seed(cache.restart_guess, cache.mesh))
    retry = (; mesh, mesh_dt, prob, sol, u = copy(u), info, fallback = collect(vec(VectorOfArray(fallback))))
    __expand_cache!(cache)
    foreach(copyto!, cache.y₀.u, seed)
    return retry
end

function __perform_firk_iteration(
        cache::Union{FIRKCacheExpand, FIRKCacheNested}, abstol, adaptive::Bool, retry
    )
    fallback = retry === nothing ? nothing : retry.fallback
    nlprob = __construct_problem(cache, copy(vec(cache.y₀)), copy(cache.y₀), fallback)
    if nlprob === nothing
        copyto!(resize!(cache.mesh, length(retry.mesh)), retry.mesh)
        copyto!(resize!(cache.mesh_dt, length(retry.mesh_dt)), retry.mesh_dt)
        __expand_cache!(cache)
        recursive_unflatten!(cache.y₀, retry.u)
        __restart_residual_norm(retry.prob, retry.u)
        return retry.sol, retry.info, 2 * abstol, nothing
    end
    solve_alg = __concrete_solve_algorithm(nlprob, cache.alg.nlsolve, cache.alg.optimize)
    kwargs = __concrete_kwargs(
        cache.alg.nlsolve, cache.alg.optimize, cache.nlsolve_kwargs, cache.optimize_kwargs,
        cache.verbose
    )
    initial_u = adaptive ? copy(nlprob.u0) : nlprob.u0
    sol_nlprob = __internal_solve(nlprob, solve_alg; kwargs...)
    recursive_unflatten!(cache.y₀, sol_nlprob.u)

    defect_norm = 2 * abstol

    # Early terminate if non-adaptive
    adaptive || return sol_nlprob, sol_nlprob.retcode, defect_norm, nothing

    info::ReturnCode.T = sol_nlprob.retcode

    if info == ReturnCode.Success # Nonlinear Solve was successful
        defect_norm = defect_estimate!(cache)
        # The defect is greater than 10%, the solution is not acceptable
        if !isfinite(defect_norm)
            info = ReturnCode.Unstable
        elseif defect_norm > cache.alg.defect_threshold
            info = ReturnCode.Failure
        end
    end

    if info == ReturnCode.Success # Nonlinear Solve Successful and defect norm is acceptable
        if defect_norm > abstol
            # We construct a new mesh to equidistribute the defect
            mesh, mesh_dt, _, info = mesh_selector!(cache)
            if info == ReturnCode.Success
                nodes = [similar(first(cache.y₀.u)) for _ in cache.mesh]
                for (i, m) in enumerate(cache.mesh)
                    interp_eval!(nodes[i], cache, m, mesh, mesh_dt)
                end
                seed = firk_refined_stages(cache, mesh, cache.mesh, nodes)
                retry = firk_restart!(
                    cache, seed, mesh, mesh_dt, nlprob, sol_nlprob,
                    sol_nlprob.u, ReturnCode.Unstable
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
            return sol_nlprob, info, defect_norm, nothing
        end

        mesh, mesh_dt = copy(cache.mesh), copy(cache.mesh_dt)
        fine_mesh, fine_dt = half_mesh!(copy(mesh), copy(mesh_dt))
        seed = firk_restart_guess(cache, mesh, fine_mesh)
        copyto!(resize!(cache.mesh, length(fine_mesh)), fine_mesh)
        copyto!(resize!(cache.mesh_dt, length(fine_dt)), fine_dt)
        retry = firk_restart!(cache, seed, mesh, mesh_dt, nlprob, sol_nlprob, best, info)
        return sol_nlprob, ReturnCode.Success, 2 * abstol, retry
    end

    return sol_nlprob, info, defect_norm, nothing
end

# Constructing the Nonlinear Problem
function __construct_problem(
        cache::Union{FIRKCacheNested{iip}, FIRKCacheExpand{iip}},
        y::AbstractVector, y₀::AbstractVectorOfArray,
        fallback::Union{Nothing, AbstractVector} = nothing
    ) where {iip}
    constraint = (!isnothing(cache.prob.f.inequality)) ||
        (!isnothing(cache.prob.f.equality)) ||
        (!isnothing(cache.prob.lb)) ||
        (!isnothing(cache.prob.ub))
    return __construct_problem(cache, y, y₀, Val(constraint), fallback)
end

# Constructing the Nonlinear Problem
function __construct_problem(
        cache::Union{FIRKCacheNested{iip}, FIRKCacheExpand{iip}},
        y::AbstractVector, y₀::AbstractVectorOfArray, constraint::Val{constrained}, fallback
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
        ) -> __firk_loss_bc!(du, u, p, pt, cache.bc, cache.y, cache.mesh, cache, trait)
    else
        @closure (
            u, p,
        ) -> __firk_loss_bc(u, p, pt, cache.bc, cache.y, cache.mesh, cache, trait)
    end

    loss_collocation = if iip
        @closure (
            du,
            u,
            p,
        ) -> __firk_loss_collocation!(
            du, u, p, cache.y, cache.mesh, cache.residual, cache, trait, constraint
        )
    else
        @closure (
            u,
            p,
        ) -> __firk_loss_collocation(
            u, p, cache.y, cache.mesh, cache.residual, cache, trait
        )
    end

    loss = if iip
        @closure (
            du,
            u,
            p,
        ) -> __firk_loss!(
            du, u, p, cache.y, pt, cache.bc, cache.residual,
            cache.mesh, cache, eval_sol, trait, constraint
        )
    else
        @closure (
            u,
            p,
        ) -> __firk_loss(
            u, p, cache.y, pt, cache.bc, cache.mesh, cache, eval_sol, trait
        )
    end

    if !isnothing(cache.alg.optimize)
        loss = @closure (
            du,
            u,
            p,
        ) -> __firk_loss!(
            du, u, p, cache.y, pt, cache.bc, cache.residual,
            cache.bcresid_prototype, cache.mesh, cache, eval_sol, trait, constraint
        )
    end

    if fallback !== nothing
        ncols = length(y) ÷ cache.M
        nstate = if constrained && cache isa FIRKCacheExpand && pt isa StandardBVProblem
            length(cache.f_prototype)
        else
            cache.M
        end
        nres = length(cache.bcresid_prototype) + nstate * (ncols - 1)
        __select_collocation_restart!(cache, loss, y, nres, fallback) || return nothing
    end
    return __construct_problem(cache, y, loss_bc, loss_collocation, loss, pt, constraint)
end

@inline function __firk_eval_sol!(eval_sol, y, mesh, cache)
    if eltype(first(y)) <: eltype(first(eval_sol.u))
        eval_sol.u[1:end] .= y
        return eval_sol
    end
    return EvalSol(__restructure_sol(y, cache.in_size), mesh, cache)
end

function __construct_problem(
        cache::FIRKCacheExpand{iip, T, DC, tune_parameters}, y, loss_bc::BC, loss_collocation::C,
        loss::LF, ::StandardBVProblem, ::Val{true}
    ) where {iip, T, DC, tune_parameters, BC, C, LF}
    (; prob, alg, stage, bcresid_prototype, f_prototype) = cache
    (; jac_alg) = alg
    (; bc_diffmode) = jac_alg
    N = length(cache.mesh)

    resid_bc = cache.bcresid_prototype
    L = length(resid_bc)
    L_f_prototype = length(f_prototype)
    resid_collocation = safe_similar(y, L_f_prototype * (N - 1) * (stage + 1))

    cache_bc = if iip
        DI.prepare_jacobian(
            loss_bc, resid_bc, bc_diffmode, y, Constant(cache.p); strict = Val(false)
        )
    else
        DI.prepare_jacobian(
            loss_bc, bc_diffmode, y, Constant(cache.p); strict = Val(false)
        )
    end

    nonbc_diffmode = AutoSparse(
        get_dense_ad(jac_alg.nonbc_diffmode),
        sparsity_detector = __default_sparsity_detector(jac_alg.nonbc_diffmode),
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
        ) -> __firk_mpoint_jacobian!(
            J, J_c, u, bc_diffmode, nonbc_diffmode, cache_bc, cache_collocation,
            loss_bc, loss_collocation, resid_bc, resid_collocation, L, cache.p
        )
    else
        @closure (
            u,
            p,
        ) -> __firk_mpoint_jacobian(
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
        cache.prob, cache.problem_type, cache.alg, loss, jac,
        jac_prototype, resid_prototype, bcresid_prototype, f_prototype,
        y, cache.p, cache.M, (N - 1) * (stage + 1) + 1, cost_fun
    )
end

function __construct_problem(
        cache::FIRKCacheExpand{iip, T, DC, tune_parameters}, y, loss_bc::BC, loss_collocation::C,
        loss::LF, ::StandardBVProblem, ::Val{false}
    ) where {iip, T, DC, tune_parameters, BC, C, LF}
    (; prob, alg, stage, bcresid_prototype, f_prototype) = cache
    (; jac_alg) = alg
    (; bc_diffmode) = jac_alg
    N = length(cache.mesh)

    resid_bc = cache.bcresid_prototype
    L = length(resid_bc)
    resid_collocation = safe_similar(y, cache.M * (N - 1) * (stage + 1))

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
            block_size = cache.M * (stage + 2)
            J_full_band = BandedMatrix(
                Ones{eltype(y)}(
                    L + cache.M * (stage + 1) * (N - 1),
                    cache.M * (stage + 1) * (N - 1) + cache.M
                ),
                (block_size, block_size)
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
        ) -> __firk_mpoint_jacobian!(
            J, J_c, u, bc_diffmode, nonbc_diffmode, cache_bc, cache_collocation,
            loss_bc, loss_collocation, resid_bc, resid_collocation, L, cache.p
        )
    else
        @closure (
            u,
            p,
        ) -> __firk_mpoint_jacobian(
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
        cache.prob, cache.problem_type, cache.alg, loss, jac,
        jac_prototype, resid_prototype, bcresid_prototype, f_prototype,
        y, cache.p, cache.M, (N - 1) * (stage + 1) + 1, cost_fun
    )
end

function __construct_problem(
        cache::FIRKCacheExpand{iip, T, DC, tune_parameters}, y, loss_bc::BC, loss_collocation::C,
        loss::LF, ::TwoPointBVProblem, ::Val{true}
    ) where {iip, T, DC, tune_parameters, BC, C, LF}
    (; jac_alg) = cache.alg
    (; stage, bcresid_prototype, f_prototype) = cache
    N = length(cache.mesh)

    resid_collocation = safe_similar(y, cache.M * (N - 1) * (stage + 1))

    resid = vcat(
        @view(cache.bcresid_prototype[1:prod(cache.resid_size[1])]), resid_collocation,
        @view(cache.bcresid_prototype[(prod(cache.resid_size[1]) + 1):end])
    )
    L = length(cache.bcresid_prototype)

    diffmode = if jac_alg.diffmode isa AutoSparse
        AutoSparse(
            get_dense_ad(jac_alg.diffmode);
            sparsity_detector = __default_sparsity_detector(jac_alg.diffmode),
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
        DI.prepare_jacobian(loss, diffmode, y, Constant(cache.p); strict = Val(false))
    end

    jac_prototype = if iip
        DI.jacobian(loss, resid, diffcache, diffmode, y, Constant(cache.p))
    else
        DI.jacobian(loss, diffcache, diffmode, y, Constant(cache.p))
    end

    jac = if iip
        @closure (
            J, u,
            p,
        ) -> __firk_2point_jacobian!(J, u, diffmode, diffcache, loss, resid, cache.p)
    else
        @closure (
            u,
            p,
        ) -> __firk_2point_jacobian(
            u, jac_prototype, diffmode, diffcache, loss, cache.p
        )
    end

    cost_fun = __build_cost(
        prob.f.cost, cache, cache.mesh, cache.M;
        tune_parameters, cache.p
    )

    resid_prototype = copy(resid)
    return __construct_internal_problem(
        cache.prob, cache.problem_type, cache.alg, loss, jac,
        jac_prototype, resid_prototype, bcresid_prototype, f_prototype,
        y, cache.p, cache.M, (N - 1) * (stage + 1) + 1, cost_fun
    )
end

function __construct_problem(
        cache::FIRKCacheExpand{iip, T, DC, tune_parameters}, y, loss_bc::BC, loss_collocation::C,
        loss::LF, ::TwoPointBVProblem, ::Val{false}
    ) where {iip, T, DC, tune_parameters, BC, C, LF}
    (; jac_alg) = cache.alg
    (; stage, bcresid_prototype, f_prototype, prob) = cache
    N = length(cache.mesh)

    resid_collocation = safe_similar(y, cache.M * (N - 1) * (stage + 1))

    resid = vcat(
        @view(cache.bcresid_prototype[1:prod(cache.resid_size[1])]), resid_collocation,
        @view(cache.bcresid_prototype[(prod(cache.resid_size[1]) + 1):end])
    )
    L = length(cache.bcresid_prototype)

    diffmode = if jac_alg.diffmode isa AutoSparse
        block_size = cache.M * (stage + 2)
        J_full_band = BandedMatrix(
            Ones{eltype(y)}(
                L + cache.M * (stage + 1) * (N - 1), cache.M *
                    (stage + 1) *
                    (N - 1) + cache.M
            ),
            (block_size, block_size)
        )
        sparse_jacobian_prototype = __generate_sparse_jacobian_prototype(
            cache, cache.problem_type,
            @view(cache.bcresid_prototype[1:prod(cache.resid_size[1])]),
            @view(cache.bcresid_prototype[(prod(cache.resid_size[1]) + 1):end]),
            cache.M, N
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
        DI.prepare_jacobian(loss, diffmode, y, Constant(cache.p); strict = Val(false))
    end

    jac_prototype = if iip
        DI.jacobian(loss, resid, diffcache, diffmode, y, Constant(cache.p))
    else
        DI.jacobian(loss, diffcache, diffmode, y, Constant(cache.p))
    end

    jac = if iip
        @closure (
            J, u,
            p,
        ) -> __firk_2point_jacobian!(J, u, diffmode, diffcache, loss, resid, cache.p)
    else
        @closure (
            u,
            p,
        ) -> __firk_2point_jacobian(
            u, jac_prototype, diffmode, diffcache, loss, cache.p
        )
    end

    cost_fun = __build_cost(
        prob.f.cost, cache, cache.mesh, cache.M;
        tune_parameters, cache.p
    )

    resid_prototype = copy(resid)
    return __construct_internal_problem(
        cache.prob, cache.problem_type, cache.alg, loss, jac,
        jac_prototype, resid_prototype, bcresid_prototype, f_prototype,
        y, cache.p, cache.M, (N - 1) * (stage + 1) + 1, cost_fun
    )
end

function __construct_problem(
        cache::FIRKCacheNested{iip, T, DC, tune_parameters}, y, loss_bc::BC, loss_collocation::C,
        loss::LF, ::StandardBVProblem, ::Val{true}
    ) where {iip, T, DC, tune_parameters, BC, C, LF}
    (; jac_alg) = cache.alg
    (; bc_diffmode) = jac_alg
    (; bcresid_prototype, f_prototype) = cache
    N = length(cache.mesh)
    resid_bc = cache.bcresid_prototype
    L = length(resid_bc)
    resid_collocation = safe_similar(y, cache.M * (N - 1))
    cache_bc = if iip
        DI.prepare_jacobian(
            loss_bc, resid_bc, bc_diffmode, y, Constant(cache.p); strict = Val(false)
        )
    else
        DI.prepare_jacobian(
            loss_bc, bc_diffmode, y, Constant(cache.p); strict = Val(false)
        )
    end

    nonbc_diffmode = AutoSparse(
        get_dense_ad(jac_alg.nonbc_diffmode),
        sparsity_detector = __default_sparsity_detector(jac_alg.nonbc_diffmode),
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
        ) -> __firk_mpoint_jacobian!(
            J, J_c, u, bc_diffmode, nonbc_diffmode, cache_bc, cache_collocation,
            loss_bc, loss_collocation, resid_bc, resid_collocation, L, cache.p
        )
    else
        @closure (
            u,
            p,
        ) -> __firk_mpoint_jacobian(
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
        cache.prob, cache.problem_type, cache.alg, loss, jac, jac_prototype,
        resid_prototype, bcresid_prototype, f_prototype, y, cache.p, cache.M, N, cost_fun
    )
end

function __construct_problem(
        cache::FIRKCacheNested{iip, T, DC, tune_parameters}, y, loss_bc::BC, loss_collocation::C,
        loss::LF, ::StandardBVProblem, ::Val{false}
    ) where {iip, T, DC, tune_parameters, BC, C, LF}
    (; jac_alg) = cache.alg
    (; bc_diffmode) = jac_alg
    (; bcresid_prototype, f_prototype, prob) = cache
    N = length(cache.mesh)
    resid_bc = cache.bcresid_prototype
    L = length(resid_bc)
    resid_collocation = safe_similar(y, cache.M * (N - 1))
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
        ) -> __firk_mpoint_jacobian!(
            J, J_c, u, bc_diffmode, nonbc_diffmode, cache_bc, cache_collocation,
            loss_bc, loss_collocation, resid_bc, resid_collocation, L, cache.p
        )
    else
        @closure (
            u,
            p,
        ) -> __firk_mpoint_jacobian(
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
        cache.prob, cache.problem_type, cache.alg, loss, jac, jac_prototype,
        resid_prototype, bcresid_prototype, f_prototype, y, cache.p, cache.M, N, cost_fun
    )
end

function __construct_problem(
        cache::FIRKCacheNested{iip, T, DC, tune_parameters}, y, loss_bc::BC, loss_collocation::C,
        loss::LF, ::TwoPointBVProblem, ::Val{true}
    ) where {iip, T, DC, tune_parameters, BC, C, LF}
    (; jac_alg) = cache.alg
    (; bcresid_prototype, f_prototype) = cache
    N = length(cache.mesh)

    resid = vcat(
        @view(cache.bcresid_prototype[1:prod(cache.resid_size[1])]),
        safe_similar(y, cache.M * (N - 1)),
        @view(cache.bcresid_prototype[(prod(cache.resid_size[1]) + 1):end])
    )

    diffmode = if jac_alg.diffmode isa AutoSparse
        AutoSparse(
            get_dense_ad(jac_alg.diffmode);
            sparsity_detector = __default_sparsity_detector(jac_alg.diffmode),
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
        DI.prepare_jacobian(loss, diffmode, y, Constant(cache.p); strict = Val(false))
    end

    jac_prototype = if iip
        DI.jacobian(loss, resid, diffcache, diffmode, y, Constant(cache.p))
    else
        DI.jacobian(loss, diffcache, diffmode, y, Constant(cache.p))
    end

    jac = if iip
        @closure (
            J, u,
            p,
        ) -> __firk_2point_jacobian!(J, u, diffmode, diffcache, loss, resid, cache.p)
    else
        @closure (
            u,
            p,
        ) -> __firk_2point_jacobian(
            u, jac_prototype, diffmode, diffcache, loss, cache.p
        )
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

function __construct_problem(
        cache::FIRKCacheNested{iip, T, DC, tune_parameters}, y, loss_bc::BC, loss_collocation::C,
        loss::LF, ::TwoPointBVProblem, ::Val{false}
    ) where {iip, T, DC, tune_parameters, BC, C, LF}
    (; jac_alg) = cache.alg
    (; bcresid_prototype, f_prototype, prob) = cache
    N = length(cache.mesh)

    resid = vcat(
        @view(cache.bcresid_prototype[1:prod(cache.resid_size[1])]),
        safe_similar(y, cache.M * (N - 1)),
        @view(cache.bcresid_prototype[(prod(cache.resid_size[1]) + 1):end])
    )

    diffmode = if jac_alg.diffmode isa AutoSparse
        sparse_jacobian_prototype = __generate_sparse_jacobian_prototype(
            cache, cache.problem_type,
            @view(cache.bcresid_prototype[1:prod(cache.resid_size[1])]),
            @view(cache.bcresid_prototype[(prod(cache.resid_size[1]) + 1):end]),
            cache.M, N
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
        DI.prepare_jacobian(loss, diffmode, y, Constant(cache.p); strict = Val(false))
    end

    jac_prototype = if iip
        DI.jacobian(loss, resid, diffcache, diffmode, y, Constant(cache.p))
    else
        DI.jacobian(loss, diffcache, diffmode, y, Constant(cache.p))
    end

    jac = if iip
        @closure (
            J, u,
            p,
        ) -> __firk_2point_jacobian!(J, u, diffmode, diffcache, loss, resid, cache.p)
    else
        @closure (
            u,
            p,
        ) -> __firk_2point_jacobian(
            u, jac_prototype, diffmode, diffcache, loss, cache.p
        )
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

@views function __firk_loss!(
        resid, u, p, y, pt::StandardBVProblem, bc!::BC, residual, mesh,
        cache, eval_sol, trait::DiffCacheNeeded, constraint
    ) where {BC}
    y_ = recursive_unflatten!(y, u)
    resids = [get_tmp(r, u) for r in residual]
    Φ!(resids[2:end], cache, y_, u, trait, constraint)
    eval_sol = __firk_eval_sol!(eval_sol, y_, mesh, cache)
    eval_bc_residual!(resids[1], pt, bc!, eval_sol, p, mesh)
    recursive_flatten!(resid, resids)
    return nothing
end

@views function __firk_loss!(
        resid, u, p, y, pt::StandardBVProblem, bc!::BC, residual, mesh,
        cache, eval_sol, trait::NoDiffCacheNeeded, constraint
    ) where {BC}
    y_ = recursive_unflatten!(y, u)
    Φ!(residual[2:end], cache, y_, u, trait, constraint)
    eval_sol = __firk_eval_sol!(eval_sol, y_, mesh, cache)
    eval_bc_residual!(residual[1], pt, bc!, eval_sol, p, mesh)
    recursive_flatten!(resid, residual)
    return nothing
end

# loss function for optimization based solvers
@views function __firk_loss!(
        resid, u, p, y, pt::StandardBVProblem, bc!::BC, residual,
        bcresid_prototype, mesh, cache, _, trait, constraint
    ) where {BC}
    bcresid = length(cache.bcresid_prototype)
    __firk_loss_bc!(resid[1:bcresid], u, p, pt, bc!, y, mesh, cache, trait)
    __firk_loss_collocation!(
        resid[(bcresid + 1):end], u, p, y, mesh, residual, cache, trait, constraint
    )
    return nothing
end

@views function __firk_loss!(
        resid, u, p, y::AbstractVector, pt::TwoPointBVProblem, bc!::Tuple{BC1, BC2},
        residual, mesh, cache, _, trait::DiffCacheNeeded, constraint
    ) where {BC1, BC2}
    y_ = recursive_unflatten!(y, u)
    resids = [get_tmp(r, u) for r in residual]
    resida = resids[1][1:prod(cache.resid_size[1])]
    residb = resids[1][(prod(cache.resid_size[1]) + 1):end]
    eval_bc_residual!((resida, residb), pt, bc!, y_, p, mesh)
    Φ!(resids[2:end], cache, y_, u, trait, constraint)
    recursive_flatten_twopoint!(resid, resids, cache.resid_size)
    return nothing
end

@views function __firk_loss!(
        resid, u, p, y, pt::TwoPointBVProblem, bc!::Tuple{BC1, BC2}, residual,
        mesh, cache, _, trait::NoDiffCacheNeeded, constraint
    ) where {BC1, BC2}
    y_ = recursive_unflatten!(y, u)
    soly_ = VectorOfArray(y_)
    resida = residual[1][1:prod(cache.resid_size[1])]
    residb = residual[1][(prod(cache.resid_size[1]) + 1):end]
    eval_bc_residual!((resida, residb), pt, bc!, soly_, p, mesh)
    Φ!(residual[2:end], cache, y_, u, trait, constraint)
    recursive_flatten_twopoint!(resid, residual, cache.resid_size)
    return nothing
end

# loss function for optimization based solvers
@views function __firk_loss!(
        resid, u, p, y, pt::TwoPointBVProblem, bc!::Tuple{BC1, BC2}, residual,
        bcresid_prototype, mesh, cache, _, trait, constraint
    ) where {BC1, BC2}
    __firk_loss!(resid, u, p, y, pt, bc!, residual, mesh, cache, nothing, trait, constraint)
    return nothing
end

@views function __firk_loss(
        u, p, y, pt::StandardBVProblem, bc::BC, mesh, cache, eval_sol, trait
    ) where {BC}
    y_ = recursive_unflatten!(y, u)
    eval_sol = __firk_eval_sol!(eval_sol, y_, mesh, cache)
    resid_bc = eval_bc_residual(pt, bc, eval_sol, p, mesh)
    resid_co = Φ(cache, y_, u, trait)
    return vcat(resid_bc, mapreduce(vec, vcat, resid_co))
end

@views function __firk_loss(
        u, p, y::AbstractVector, pt::TwoPointBVProblem,
        bc::Tuple{BC1, BC2}, mesh, cache, _, trait
    ) where {BC1, BC2}
    y_ = recursive_unflatten!(y, u)
    resid_bca, resid_bcb = eval_bc_residual(pt, bc, y_, p, mesh)
    resid_co = Φ(cache, y_, u, trait)
    return vcat(resid_bca, mapreduce(vec, vcat, resid_co), resid_bcb)
end

@views function __firk_loss_bc!(
        resid, u, p, pt, bc!::BC, y, mesh,
        cache::Union{FIRKCacheNested, FIRKCacheExpand}, trait
    ) where {BC}
    y_ = recursive_unflatten!(y, u)
    eval_sol = EvalSol(__restructure_sol(y_, cache.in_size), mesh, cache)
    eval_bc_residual!(resid, pt, bc!, eval_sol, p, mesh)
    return nothing
end

@views function __firk_loss_bc(
        u, p, pt, bc!::BC, y, mesh,
        cache::Union{FIRKCacheNested, FIRKCacheExpand}, trait
    ) where {BC}
    y_ = recursive_unflatten!(y, u)
    eval_sol = EvalSol(__restructure_sol(y_, cache.in_size), mesh, cache)
    return eval_bc_residual(pt, bc!, eval_sol, p, mesh)
end

@views function __firk_loss_collocation!(
        resid, u, p, y, mesh, residual, cache, trait::DiffCacheNeeded, constraint
    )
    y_ = recursive_unflatten!(y, u)
    resids = [get_tmp(r, u) for r in residual[2:end]]
    Φ!(resids, cache, y_, u, trait, constraint)
    recursive_flatten!(resid, resids)
    return nothing
end

@views function __firk_loss_collocation!(
        resid, u, p, y, mesh, residual, cache, trait::NoDiffCacheNeeded, constraint
    )
    y_ = recursive_unflatten!(y, u)
    resids = view(residual, 2:lastindex(residual))
    Φ!(resids, cache, y_, u, trait, constraint)
    __firk_flatten_residuals!(resid, resids)
    return nothing
end

@views function __firk_flatten_residuals!(y::AbstractVector, x)
    i = 0
    for xᵢ in x
        copyto!(y[(i + 1):(i + length(xᵢ))], xᵢ)
        i += length(xᵢ)
    end
    return y
end

@views function __firk_loss_collocation(u, p, y, mesh, residual, cache, trait)
    y_ = recursive_unflatten!(y, u)
    resids = Φ(cache, y_, u, trait)
    return mapreduce(vec, vcat, resids)
end

function __firk_mpoint_jacobian!(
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

function __firk_mpoint_jacobian!(
        J::AlmostBandedMatrix, J_c, x, bc_diffmode, nonbc_diffmode,
        bc_diffcache, nonbc_diffcache, loss_bc::BC, loss_collocation::C,
        resid_bc, resid_collocation, L::Int, p
    ) where {BC, C}
    J_bc = fillpart(J)
    DI.jacobian!(loss_bc, resid_bc, J_bc, bc_diffcache, bc_diffmode, x, Constant(p))
    DI.jacobian!(
        loss_collocation, resid_collocation, J_c,
        nonbc_diffcache, nonbc_diffmode, x, Constant(p)
    )
    exclusive_bandpart(J) .= J_c
    finish_part_setindex!(J)
    return nothing
end

function __firk_mpoint_jacobian(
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

function __firk_mpoint_jacobian(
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

function __firk_2point_jacobian!(J, x, diffmode, diffcache, loss_fn::L, resid, p) where {L}
    DI.jacobian!(loss_fn, resid, J, diffcache, diffmode, x, Constant(p))
    return nothing
end

function __firk_2point_jacobian(x, J, diffmode, diffcache, loss_fn::L, p) where {L}
    DI.jacobian!(loss_fn, J, diffcache, diffmode, x, Constant(p))
    return J
end
