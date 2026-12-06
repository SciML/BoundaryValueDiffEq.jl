struct RestartSeed{Mesh, Values}
    mesh::Mesh
    values::Values
    sample::Union{Nothing, Function}
end

"""
    __make_restart_seed(prob, mesh, values; tune_parameters = false, adaptive = true)

Save the user guess for adaptive retries. Callable guesses can be sampled at new
points, while discrete guesses retain their original mesh and sampled states.
For `adaptive = false`, return an empty seed.
"""
function __make_restart_seed(prob, mesh, values; tune_parameters = false, adaptive = true)
    adaptive || return RestartSeed(similar(mesh, 0), similar(values, 0), nothing)
    u0, p = prob.u0, prob.p
    sample = if u0 isa Function
        t -> copy(vec(__initial_guess(u0, p, t; tune_parameters)))
    else
        nothing
    end
    return RestartSeed(copy(mesh), copy.(values), sample)
end

"""
    __sample_restart_seed(seed, mesh)

Represent the original user guess on the requested mesh.
"""
function __sample_restart_seed(seed::RestartSeed, mesh)
    sample = seed.sample
    return isnothing(sample) ?
        __interpolate_restart_guess(seed.mesh, seed.values, mesh) : map(sample, mesh)
end

"""
    __interpolate_restart_guess(mesh, values, new_mesh)

Sample a piecewise linear profile on a retry mesh. Preserve sampled endpoints and
use constant endpoint extension for stage coordinates outside the sampled range.
"""
function __interpolate_restart_guess(mesh, values, new_mesh)
    if last(mesh) < first(mesh)
        return __interpolate_restart_guess(reverse(mesh), reverse(values), new_mesh)
    end
    return map(new_mesh) do t
        t <= first(mesh) && return copy(first(values))
        t >= last(mesh) && return copy(last(values))
        i = interval(mesh, t)
        t == mesh[i + 1] && return copy(values[i + 1])
        θ = (t - mesh[i]) / (mesh[i + 1] - mesh[i])
        return (1 - θ) .* values[i] .+ θ .* values[i + 1]
    end
end

"""
    __restart_residual_norm(prob, u)

Measure the current-mesh residual or constraint violation of a restart seed.
An out-of-domain seed has an infinite score. Evaluating the residual also
refreshes its collocation workspace.
"""
function __restart_residual_norm(prob, u)
    all(isfinite, u) || return Inf
    try
        return restart_residual_norm(prob, u)
    catch err
        err isa DomainError || rethrow()
        return Inf
    end
end

function restart_residual_norm(prob::SciMLBase.AbstractNonlinearProblem, u)
    resid = restart_residual(prob, u)
    all(isfinite, resid) || return Inf
    return LinearAlgebra.norm(resid, prob isa NonlinearLeastSquaresProblem ? 2 : Inf)
end

function restart_residual(prob, u)
    if SciMLBase.isinplace(prob)
        resid = similar(prob.f.resid_prototype)
        prob.f(resid, u, prob.p)
        return resid
    end
    return prob.f(u, prob.p)
end

function restart_residual_norm(prob::OptimizationProblem, u)
    resid = similar(prob.lcons)
    prob.f.cons(resid, u, prob.p)
    all(isfinite, resid) || return Inf
    violation = LinearAlgebra.norm(max.(prob.lcons .- resid, resid .- prob.ucons, 0), Inf)
    if prob.lb !== nothing
        violation = max(violation, maximum(prob.lb .- u; init = 0))
    end
    if prob.ub !== nothing
        violation = max(violation, maximum(u .- prob.ub; init = 0))
    end
    return violation
end

"""
    __best_restart_iterate(prob, initial, returned)

Choose the better finite iterate on the solver's current mesh. The initial
iterate remains available when a solver returns a worse failed iterate.
"""
function __best_restart_iterate(prob, initial, returned)
    initial === returned && return returned
    initial_norm = __restart_residual_norm(prob, initial)
    returned_norm = __restart_residual_norm(prob, returned)
    return isfinite(initial_norm) && (!isfinite(returned_norm) || initial_norm < returned_norm) ?
        initial : returned
end

"""
    __retain_restart_solution(prob, sol, u)

Associate a failed solve with the retained iterate and its residual or objective.
Preserve the solver's return code and statistics.
"""
function __retain_restart_solution(prob, sol::SciMLBase.NonlinearSolution, u)
    u === sol.u && return sol
    @set! sol.u = copy(u)
    @set! sol.resid = restart_residual(prob, u)
    return sol
end

function __retain_restart_solution(prob, sol::SciMLBase.OptimizationSolution, u)
    u === sol.u && return sol
    @set! sol.u = copy(u)
    @set! sol.objective = prob.f(u, prob.p)
    return sol
end

"""
    __select_restart_guess!(prob, candidate)

Compare the two guesses using the residual on the current mesh. On a finite
score, put the better guess in `prob.u0` and return `true`.
"""
function __select_restart_guess!(prob, candidate)
    candidate_norm = __restart_residual_norm(prob, candidate)
    current_norm = __restart_residual_norm(prob, prob.u0)
    if isfinite(candidate_norm) && (!isfinite(current_norm) || candidate_norm < current_norm)
        copyto!(prob.u0, candidate)
        __restart_residual_norm(prob, prob.u0)
        return true
    end
    return isfinite(current_norm)
end

"""
    __select_collocation_restart!(cache, loss, y, nres, fallback)

Select a retry seed using the collocation problem's residual layout. The probe
requires no Jacobian preparation or nonlinear solver setup.
"""
function __select_collocation_restart!(cache, loss, y, nres, fallback)
    T = eltype(y)
    resid = similar(y, nres)
    jac_prototype = spzeros(T, nres, length(y))
    probe = __construct_internal_problem(
        cache.prob, cache.problem_type, cache.alg, loss, nothing, jac_prototype,
        resid, cache.bcresid_prototype, cache.f_prototype, y, cache.p,
        cache.M, length(y) ÷ cache.M, (_, _) -> zero(T)
    )
    return __select_restart_guess!(probe, fallback)
end
