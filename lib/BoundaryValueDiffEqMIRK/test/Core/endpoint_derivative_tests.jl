using ADTypes: AutoFiniteDiff, AutoForwardDiff, AutoSparse, KnownJacobianSparsityDetector
import BoundaryValueDiffEqMIRK as MIRK
using BoundaryValueDiffEqCore: BVPJacobianAlgorithm
using ForwardDiff: Dual
using LinearAlgebra: Diagonal, I
using SciMLBase: BVPFunction, BVProblem, init, solve, successful_retcode
using SparseArrays: nnz, sparse
using SparseConnectivityTracer: TracerLocalSparsityDetector, TracerSparsityDetector
using StaticArrays: MVector
using Test

@testset "MIRK boundary callback endpoint derivatives" begin
    for alg in (MIRK.MIRK2(), MIRK.MIRK3(), MIRK.MIRK4(), MIRK.MIRK5(), MIRK.MIRK6(), MIRK.MIRK6I())
        @testset "Unit slopes with $(nameof(typeof(alg)))" begin
            unit_rhs!(du, u, p, t) = (du[1] = 1)
            value_bc!(res, u, p, t) = (res[1] = u(0.0)[1])
            prob = BVProblem(unit_rhs!, value_bc!, (p, t) -> [t], (0.0, 1.0))
            cache = init(prob, alg; dt = 0.25, adaptive = false)

            u = MIRK.EvalSol([[t] for t in cache.mesh], cache.mesh, cache)
            @test u(0.0, Val{1})[1] ≈ 1
            @test u(1.0, Val{1})[1] ≈ 1
        end
    end

    exponential_rhs(u, p, t) = [u[2], u[1]]
    function exponential_rhs!(du, u, p, t)
        du[1] = u[2]
        du[2] = u[1]
        return nothing
    end
    slope_bc(u, p, t) = [u(0.0, Val{1})[1] - 1, u(1.0, Val{1})[1] - exp(1)]
    function slope_bc!(res, u, p, t)
        res[1] = u(0.0, Val{1})[1] - 1
        res[2] = u(1.0, Val{1})[1] - exp(1)
        return nothing
    end

    for (label, alg) in (
            ("default Jacobian", MIRK.MIRK4()),
            ("finite-difference Jacobian", MIRK.MIRK4(jac_alg = BVPJacobianAlgorithm(AutoFiniteDiff()))),
        )
        for (iip, f, bc) in ((true, exponential_rhs!, slope_bc!), (false, exponential_rhs, slope_bc))
            @testset "$label, in-place = $iip" begin
                prob = BVProblem(f, bc, [1.0, 1.0], (0.0, 1.0))
                cache = init(prob, alg; dt = 0.25, adaptive = false)
                trait = MIRK.__cache_trait(cache.alg.jac_alg)

                # Keep the stage buffers fixed across the two trial evaluations.
                for k in cache.k_discrete
                    fill!(k isa AbstractMatrix ? k : k.du, 0)
                end
                foreach(k -> fill!(k, 0), cache.k_interp.u)
                loss = if iip
                    trial -> begin
                        residual = similar(trial, 2)
                        MIRK.__mirk_loss_bc!(
                            residual, trial, cache.p, cache.problem_type, cache.bc,
                            cache.y, cache.mesh, cache, trait
                        )
                        return residual
                    end
                else
                    trial -> MIRK.__mirk_loss_bc(
                        trial, cache.p, cache.problem_type, cache.bc,
                        cache.y, cache.mesh, cache, trait
                    )
                end

                trial = repeat([1.0, 1.0], length(cache.mesh))
                changed = copy(trial)
                changed[[2, lastindex(changed)]] .= 3
                @test loss(trial) ≈ [0, 1 - exp(1)]
                @test loss(changed) - loss(trial) ≈ [2, 2]

                expected_jac = zeros(2, length(trial))
                expected_jac[1, 2] = expected_jac[2, end] = 1
                @test MIRK.DI.jacobian(loss, cache.alg.jac_alg.bc_diffmode, trial) ≈ expected_jac

                sol = solve(prob, alg; dt = 0.25, adaptive = false)
                @test successful_retcode(sol)
                @test [first(sol.u)[2], last(sol.u)[2]] ≈ [1, exp(1)] atol = 1.0e-6
            end
        end
    end
end

@testset "Flat endpoint derivatives for matrix states" begin
    tspan = (0.0, 1.0)
    initial = [1.0 3.0; 2.0 4.0]
    target = [1.0, 2.0, 3 * exp(1), 4 * exp(1)]
    paired_slopes(left::AbstractVector, right::AbstractVector) = [left[1:2]; right[3:4]]

    matrix_rhs(u::AbstractMatrix, p, t) = u
    matrix_rhs!(du::AbstractMatrix, u::AbstractMatrix, p, t) = copyto!(du, u)
    function matrix_bc(sol, p, t)
        return paired_slopes(sol(0.0, Val{1}), sol(1.0, Val{1})) - target
    end
    matrix_bc!(res, sol, p, t) = copyto!(res, matrix_bc(sol, p, t))
    for (f, bc) in ((matrix_rhs!, matrix_bc!), (matrix_rhs, matrix_bc))
        @testset "$(nameof(f))" begin
            prob = BVProblem(BVPFunction(f, bc; bcresid_prototype = zeros(4)), ones(2, 2), tspan)
            sol = solve(prob, MIRK.MIRK4(); dt = 0.125, adaptive = false)
            @test successful_retcode(sol)
            @test vec(first(sol.u)) ≈ vec(initial) atol = 2.0e-5
            @test vec(last(sol.u)) ≈ exp(1) .* vec(initial) atol = 2.0e-5
        end
    end
end

@testset "Out-of-place endpoint slopes have independent storage" begin
    identity_rhs(u, p, t) = u
    value_bc(sol, p, t) = sol(0.0) .- 1
    prob = BVProblem(identity_rhs, value_bc, [1.0], (0.0, 1.0))
    cache = init(prob, MIRK.MIRK4(); dt = 0.25, adaptive = false)
    states = [[1.0 + t] for t in cache.mesh]
    sol = MIRK.EvalSol(states, cache.mesh, cache)
    for t in (0.0, 1.0)
        slope = sol(t, Val{1})
        @test slope == [1.0 + t]
        slope[1] = 7.0
        @test sol(t) == [1.0 + t]
        @test sol(t, Val{1}) == [1.0 + t]
    end
end

@testset "Split boundary and RHS Jacobians" begin
    strict_rhs(u::AbstractVector{Float64}, p, t) = p .* u
    function strict_rhs!(du::AbstractVector{Float64}, u::AbstractVector{Float64}, p, t)
        du .= p .* u
        return nothing
    end
    slope_bc(sol, p, t) = [sol(first(t), Val{1})[1] - p]
    slope_bc!(res, sol, p, t) = copyto!(res, slope_bc(sol, p, t))
    global_bc = AutoSparse(AutoForwardDiff(); sparsity_detector = TracerSparsityDetector())
    for bc_diffmode in (AutoForwardDiff(), missing, global_bc)
        for (f, bc) in ((strict_rhs!, slope_bc!), (strict_rhs, slope_bc))
            @testset "$(nameof(f)), boundary mode $(bc_diffmode)" begin
                jac_alg = BVPJacobianAlgorithm(; bc_diffmode, nonbc_diffmode = AutoFiniteDiff())
                prob = BVProblem(f, bc, [0.5], (0.5, 1.5), 2.0)
                sol = solve(prob, MIRK.MIRK4(; jac_alg); dt = 0.125, adaptive = false)
                @test successful_retcode(sol)
                @test first(sol.u)[1] ≈ 1.0
                @test last(sol.u)[1] ≈ exp(2) rtol = 3.0e-5
            end
        end
    end
end

@testset "Endpoint slope honors the RHS finite-difference step" begin
    square_rhs(u, p, t) = u .^ 2
    value_bc(sol, p, t) = sol(0.0)
    prob = BVProblem(square_rhs, value_bc, [2.0], (0.0, 1.0))
    bc_diffmode = AutoForwardDiff()
    nonbc_diffmode = AutoFiniteDiff(; relstep = 0.0, absstep = 0.25)
    jac_alg = BVPJacobianAlgorithm(; bc_diffmode, nonbc_diffmode)
    cache = init(prob, MIRK.MIRK4(; jac_alg); dt = 0.25, adaptive = false)
    function endpoint_slope(x)
        sol = MIRK.EvalSol(fill(x, length(cache.mesh)), cache.mesh, cache)
        return sol(0.0, Val{1})
    end
    slope_jac = MIRK.DI.jacobian(endpoint_slope, bc_diffmode, [2.0])
    @test only(slope_jac) ≈ (2.25^2 - 2.0^2) / 0.25
end

@testset "Time-dependent endpoint and polynomial derivatives" begin
    rhs(u, p, t) = [p + 2t]
    bc(sol, p, t) = [sol(first(t))[1]]
    prob = BVProblem(rhs, bc, [0.0], (0.5, 1.5), 3.0)
    for method in (MIRK.MIRK2, MIRK.MIRK3, MIRK.MIRK4, MIRK.MIRK5, MIRK.MIRK6, MIRK.MIRK6I)
        for jac_alg in (BVPJacobianAlgorithm(), BVPJacobianAlgorithm(AutoFiniteDiff()))
            @testset "$method, $(jac_alg.bc_diffmode)" begin
                cache = init(prob, method(; jac_alg); dt = 0.25, adaptive = false)
                for (i, dt) in enumerate(cache.mesh_dt)
                    k = cache.k_discrete[i]
                    discrete = k isa AbstractMatrix ? k : k.du
                    c = @view cache.TU.c[1:cache.stage]
                    discrete[1, :] .= prob.p .+ 2 .* (cache.mesh[i] .+ dt .* c)
                    cache.k_interp.u[i][1, :] .= prob.p .+ 2 .* (cache.mesh[i] .+ dt .* cache.ITU.c_star)
                end
                sol = MIRK.EvalSol([[3t + t^2] for t in cache.mesh], cache.mesh, cache)
                @test sol(0.5, Val{1}) ≈ [4.0]
                @test sol(1.5, Val{1}) ≈ [6.0]
                @test sol(0.625, Val{1}) ≈ [4.25]
                @test sol(1.375, Val{1}) ≈ [5.75]
            end
        end
    end
end

@testset "Endpoint RHS calling conventions in solve" begin
    function endpoint_bc(sol, p, t)
        return [only(sol(first(t))) + only(sol(first(t), Val{1})) - 2.0]
    end
    endpoint_bc!(res, sol, p, t) = copyto!(res, endpoint_bc(sol, p, t))

    function check_unit_slope(f, bc, guess, alg)
        prob = BVProblem(f, bc, guess, (0.0, 1.0))
        sol = solve(prob, alg; dt = 0.25, adaptive = false)
        @test successful_retcode(sol)
        @test [only(first(sol.u)), only(last(sol.u))] ≈ [1.0, 2.0]
    end

    @testset "Branching RHS with global tracing" begin
        branching_rhs(u, p, t) = [u[1] > 0 ? 1.0 : 2.0]
        bc_diffmode = AutoSparse(AutoForwardDiff(); sparsity_detector = TracerSparsityDetector())
        jac_alg = BVPJacobianAlgorithm(; bc_diffmode, nonbc_diffmode = AutoForwardDiff())
        check_unit_slope(branching_rhs, endpoint_bc, [1.5], MIRK.MIRK4(; jac_alg))
    end

    @testset "Typed RHS with default local tracing" begin
        strict_rhs(u::AbstractVector{<:Union{Float64, Dual}}, p, t) = [1.0]
        function local_bc(sol, p, t)
            slope = only(sol(first(t), Val{1}))
            return [slope > 0 ? only(sol(first(t))) + slope - 2.0 : 1.0]
        end
        check_unit_slope(strict_rhs, local_bc, [1.5], MIRK.MIRK4())
    end

    for guess in (1.5, [1.5])
        @testset "Scalar RHS with guess $guess" begin
            scalar_rhs(u, p, t) = 1.0
            check_unit_slope(scalar_rhs, endpoint_bc, guess, MIRK.MIRK4())
        end
    end

    @testset "In-place RHS accepting a stage column" begin
        stage_rhs!(du::SubArray, u, p, t) = fill!(du, 1.0)
        value_bc!(res, sol, p, t) = (res[1] = only(sol(first(t))) - 1.0)
        check_unit_slope(stage_rhs!, value_bc!, [1.5], MIRK.MIRK4())
        check_unit_slope(stage_rhs!, endpoint_bc!, [1.5], MIRK.MIRK4())
    end
end

@testset "Signed endpoint zeros in boundary sparsity tracing" begin
    rhs(u, p, t) = [-0.0, 0.0]
    typed_rhs(u::AbstractVector{<:Union{Float64, Dual}}, p, t) = rhs(u, p, t)

    function branch_bc(sol, p, t)
        left, right = first(t), last(t)
        slope = sol(left, Val{1})[1]
        value = atan(slope, -1.0) < 0 ? sol(left)[1] : sol(right)[2]
        return [value - 1.0, sol(right)[2] - 2.0]
    end

    for f in (rhs, typed_rhs)
        @testset "$(nameof(f))" begin
            prob = BVProblem(f, branch_bc, [0.5, 0.5], (0.0, 1.0))
            sol = solve(prob, MIRK.MIRK4(); dt = 0.25, adaptive = false, nlsolve_kwargs = (; maxiters = 5))
            @test successful_retcode(sol)
            @test first(sol.u) ≈ [1.0, 2.0]
            @test last(sol.u) ≈ [1.0, 2.0]
        end
    end
end

@testset "Endpoint RHS times match collocation promotion" begin
    rhs(u, p, t::Float64) = [p + t]
    rhs!(du, u, p, t::Float64) = (du[1] = p + t)

    function bc(sol, p, t)
        left, right = first(t), last(t)
        return [only(sol(left)) + only(sol(left, Val{1})) + only(sol(right, Val{1})) - 4.5]
    end
    bc!(du, sol, p, t) = copyto!(du, bc(sol, p, t))

    for (f, boundary) in ((rhs, bc), (rhs!, bc!))
        @testset "$(nameof(f))" begin
            prob = BVProblem(f, boundary, [0.5], (0.25f0, 1.25f0), 1.0)
            sol = solve(prob, MIRK.MIRK4(); dt = 0.25f0, adaptive = false)
            @test successful_retcode(sol)
            @test [only(first(sol.u)), only(last(sol.u))] ≈ [1.0, 2.75]
        end
    end
end

@testset "Constant endpoint RHS has an identity boundary Jacobian" begin
    n = 128
    rhs(u, p, t) = 0.0
    bc(sol, p, t) = sol(first(t)) .+ sol(first(t), Val{1}) .- 1
    global_bc = AutoSparse(AutoForwardDiff(); sparsity_detector = TracerSparsityDetector())
    for jac_alg in (BVPJacobianAlgorithm(), BVPJacobianAlgorithm(; bc_diffmode = global_bc))
        @testset "$(jac_alg.bc_diffmode)" begin
            prob = BVProblem(rhs, bc, zeros(n), (0.0, 1.0))
            cache = init(prob, MIRK.MIRK4(; jac_alg); dt = 0.5, adaptive = false)
            trait = MIRK.__cache_trait(cache.alg.jac_alg)
            loss = x -> MIRK.__mirk_loss_bc(
                x, cache.p, cache.problem_type, cache.bc, cache.y, cache.mesh, cache, trait
            )
            trial = zeros(n * length(cache.mesh))
            jac = MIRK.DI.jacobian(loss, cache.alg.jac_alg.bc_diffmode, trial)
            @test jac == sparse(1:n, 1:n, ones(n), n, length(trial))
            if jac_alg.bc_diffmode === nothing
                @test count(!iszero, jac) == n
            else
                @test nnz(jac) == n
            end
        end
    end
end

@testset "Derivative boundaries with identity mass matrices" begin
    rhs(u, p, t) = 2 .* u
    bc(sol, p, t) = sol(first(t), Val{1}) .- 2
    for mass_matrix in (I, Matrix{Float64}(I, 1, 1), Diagonal(ones(1)))
        @testset "$(typeof(mass_matrix))" begin
            prob = BVProblem(BVPFunction(rhs, bc; mass_matrix), [0.5], (0.0, 1.0))
            sol = solve(prob, MIRK.MIRK4(); dt = 0.125, adaptive = false)
            @test successful_retcode(sol)
            @test only(first(sol.u)) ≈ 1.0
            @test only(last(sol.u)) ≈ exp(2) rtol = 3.0e-5
        end
    end
end

@testset "Endpoint sparsity remains valid across trial states" begin
    rhs(u, p, t) = [u[2] > 0 ? u[2]^2 : zero(u[2]), zero(u[2])]
    function bc(sol, p, t)
        t0 = first(t)
        u = sol(t0)
        return [u[1] + sol(t0, Val{1})[1], u[2]]
    end
    prob = BVProblem(rhs, bc, zeros(2), (0.0, 1.0))
    cache = init(prob, MIRK.MIRK4(); dt = 0.5, adaptive = false)
    trait = MIRK.__cache_trait(cache.alg.jac_alg)
    loss = x -> MIRK.__mirk_loss_bc(
        x, cache.p, cache.problem_type, cache.bc, cache.y, cache.mesh, cache, trait
    )
    trial = zeros(2 * length(cache.mesh))
    mode = cache.alg.jac_alg.bc_diffmode
    prep = MIRK.DI.prepare_jacobian(loss, mode, trial)
    trial[2] = 2
    jac = MIRK.DI.jacobian(loss, prep, mode, trial)
    @test jac ≈ sparse([1, 1, 2], [1, 2, 2], [1.0, 4.0, 1.0], 2, length(trial))
end

@testset "Endpoint RHS uses the collocation state layout" begin
    rhs(u::Vector{Float64}, p, t) = 1.0
    function rhs!(du::SubArray{Float64, 1, Matrix{Float64}}, u::Vector{Float64}, p, t)
        du[1] = 1.0
        return nothing
    end

    value_bc(sol, p, t) = [only(sol(last(t))) - 2]
    derivative_bc(sol, p, t) = [only(sol(last(t))) + only(sol(last(t), Val{1})) - 3]
    value_bc!(res, sol, p, t) = copyto!(res, value_bc(sol, p, t))
    derivative_bc!(res, sol, p, t) = copyto!(res, derivative_bc(sol, p, t))

    guess = AbstractVector{Float64}[[0.5], [0.5], [0.5], [0.5], MVector(0.5)]
    alg = MIRK.MIRK4(jac_alg = BVPJacobianAlgorithm(AutoFiniteDiff()))
    for (f, bc) in ((rhs, value_bc), (rhs, derivative_bc), (rhs!, value_bc!), (rhs!, derivative_bc!))
        @testset "$(nameof(bc))" begin
            sol = solve(BVProblem(f, bc, guess, (0.0, 1.0)), alg; adaptive = false)
            @test successful_retcode(sol)
            @test [only(first(sol.u)), only(last(sol.u))] ≈ [1, 2]
        end
    end
end

@testset "Prepared boundary Jacobian includes dependencies that appear later" begin
    rhs(u, p, t) = 2 .* u
    function bc(sol, p, t)
        t0 = first(t)
        u = sol(t0)
        return [u[1] - 1, sol(t0, Val{1})[1] * u[2] - 1]
    end

    dt = 0.25
    initial = [0.0, 1.0]
    prob = BVProblem(rhs, bc, initial, (0.0, 1.0))
    pattern = sparse([1, 2, 2], [1, 1, 2], trues(3), 2, 10)
    known = AutoSparse(AutoForwardDiff(); sparsity_detector = KnownJacobianSparsityDetector(pattern))
    local_trace = AutoSparse(AutoForwardDiff(); sparsity_detector = TracerLocalSparsityDetector())
    for (label, alg) in (
            ("default", MIRK.MIRK4()),
            ("known pattern", MIRK.MIRK4(jac_alg = BVPJacobianAlgorithm(; bc_diffmode = known))),
            ("local detector", MIRK.MIRK4(jac_alg = BVPJacobianAlgorithm(; bc_diffmode = local_trace))),
        )
        @testset "$label" begin
            cache = init(prob, alg; dt, adaptive = false)
            trial = repeat(initial, length(cache.mesh))
            nlprob = MIRK.__construct_problem(cache, trial, copy(cache.y₀))
            trial[1] = 1.0
            jac = nlprob.f.jac(trial, nlprob.p)
            @test jac[1:2, :] == sparse([1, 2, 2], [1, 1, 2], [1.0, 2.0, 2.0], 2, length(trial))

            sol = solve(prob, alg; dt, adaptive = false, nlsolve_kwargs = (; maxiters = 20))
            @test successful_retcode(sol)
            @test first(sol.u) ≈ [1.0, 0.5]
        end
    end
end

@testset "Prepared value-boundary Jacobian follows a trial-dependent branch" begin
    rhs(u, p, t) = 0.0
    function bc(sol, p, t)
        u = sol(first(t))
        return [u[1] - 1, u[1] > 0 ? u[2] - 2 : u[1] - 1]
    end
    prob = BVProblem(rhs, bc, [0.0, 1.0], (0.0, 1.0))
    cache = init(prob, MIRK.MIRK4(); dt = 0.5, adaptive = false)
    trial = repeat(prob.u0, length(cache.mesh))
    nlprob = MIRK.__construct_problem(cache, trial, copy(cache.y₀))
    trial[1] = 1.0
    jac = nlprob.f.jac(trial, nlprob.p)
    @test jac[1:2, :] == sparse([1, 2], [1, 2], ones(2), 2, length(trial))
    trial[1] = -1.0
    jac = nlprob.f.jac(trial, nlprob.p)
    @test jac[1:2, :] == sparse([1, 2], [1, 1], ones(2), 2, length(trial))
end

@testset "Boundary comparisons at a tie use the dense backend" begin
    rhs(u, p, t) = 0.0
    function bc(sol, p, t)
        u = sol(first(t))
        return [iszero(u[1]) ? zero(u[1]) : u[1], u[2]]
    end
    prob = BVProblem(rhs, bc, [1.0, 1.0], (0.0, 1.0))
    cache = init(prob, MIRK.MIRK4(); dt = 0.5, adaptive = false)
    trial = copy(cache.y₀_flat)
    nlprob = MIRK.__construct_problem(cache, trial, copy(cache.y₀))
    trial[1] = 0
    jac = nlprob.f.jac(trial, nlprob.p)
    @test jac[1:2, :] == sparse([1, 2], [1, 2], ones(2), 2, length(trial))
end

@testset "Interior derivative boundary Jacobian matches the full residual" begin
    rhs(u, p, t) = 2 .* u
    rhs!(du, u, p, t) = (du .= 2 .* u)
    bc(sol, p, t) = [sol(0.375, Val{1})[1] - 2]
    bc!(res, sol, p, t) = copyto!(res, bc(sol, p, t))
    for jac_alg in (BVPJacobianAlgorithm(), BVPJacobianAlgorithm(AutoFiniteDiff()))
        for (iip, f, boundary) in ((true, rhs!, bc!), (false, rhs, bc))
            @testset "$(jac_alg.bc_diffmode), in-place = $iip" begin
                prob = BVProblem(f, boundary, [1.0], (0.0, 1.0))
                cache = init(prob, MIRK.MIRK4(; jac_alg); dt = 0.25, adaptive = false)
                trial = copy(cache.y₀_flat)
                nlprob = MIRK.__construct_problem(cache, trial, copy(cache.y₀))
                loss = if iip
                    u -> begin
                        residual = similar(u)
                        nlprob.f(residual, u, nlprob.p)
                        return residual
                    end
                else
                    u -> nlprob.f(u, nlprob.p)
                end
                jac = copy(nlprob.f.jac_prototype)
                if iip
                    nlprob.f.jac(jac, trial, nlprob.p)
                else
                    jac = nlprob.f.jac(trial, nlprob.p)
                end
                h = 1.0e-5
                expected = map(eachindex(trial)) do j
                    perturb = zeros(length(trial))
                    perturb[j] = h
                    return (first(loss(trial + perturb)) - first(loss(trial - perturb))) / (2h)
                end
                @test sum(expected) ≈ 2
                @test jac[1, :] ≈ expected rtol = 1.0e-6
            end
        end
    end
end

@testset "Sparse stacked Jacobians reserve the full boundary block" begin
    rhs(u, p, t) = 2 .* u
    product_bc(sol, p, t) = [sol(first(t), Val{1})[1] * sol(first(t))[2] - 1]
    coupled_bc(sol, p, t) = [sol(first(t))[1] - 1; product_bc(sol, p, t)]
    initial = [0.0, 1.0]
    tspan = (0.0, 1.0)
    for (prob, expected) in (
            (
                BVProblem(BVPFunction(rhs, product_bc; bcresid_prototype = zeros(1)), initial, tspan),
                [2.0 2.0],
            ),
            (BVProblem(rhs, coupled_bc, initial, tspan; lb = [-10.0, -10.0]), [1.0 0.0; 2.0 2.0]),
        )
        @testset "$(size(expected, 1)) boundary rows" begin
            cache = init(prob, MIRK.MIRK4(); dt = 0.25, adaptive = false)
            trial = copy(cache.y₀_flat)
            nlprob = MIRK.__construct_problem(cache, trial, copy(cache.y₀))
            rows = axes(expected, 1)
            @test nnz(nlprob.f.jac_prototype[rows, :]) == length(rows) * length(trial)
            trial[1] = 1
            jac = nlprob.f.jac(trial, nlprob.p)
            @test jac[rows, 1:2] == expected
            @test nnz(jac[rows, :]) == length(rows) * length(trial)
        end
    end
end

@testset "Default boundary coloring uses one evaluation for a value-only callback" begin
    calls = Ref(0)
    rhs(u, p, t) = 0.0
    rhs!(du, u, p, t) = fill!(du, 0.0)
    function bc(sol, p, t)
        calls[] += 1
        return sol(first(t)) .- 1
    end
    bc!(res, sol, p, t) = copyto!(res, bc(sol, p, t))

    n = 16
    dt = 0.125
    for (f, boundary) in ((rhs, bc), (rhs!, bc!))
        @testset "$(nameof(boundary))" begin
            prob = BVProblem(f, boundary, zeros(n), (0.0, 1.0))
            cache = init(prob, MIRK.MIRK4(); dt, adaptive = false)
            trial = copy(cache.y₀_flat)
            nlprob = MIRK.__construct_problem(cache, trial, copy(cache.y₀))
            jac = copy(nlprob.f.jac_prototype)
            calls[] = 0
            if f === rhs!
                nlprob.f.jac(jac, trial, nlprob.p)
            else
                jac = nlprob.f.jac(trial, nlprob.p)
            end
            @test calls[] == 1
            @test jac[1:n, :] == sparse(1:n, 1:n, ones(n), n, length(trial))

            sol = solve(prob, MIRK.MIRK4(); dt, adaptive = false)
            @test successful_retcode(sol)
            @test all(u -> u ≈ ones(n), sol.u)
        end
    end
end

@testset "Trial-dependent diagonal boundary coloring" begin
    calls = Ref(0)
    rhs(u, p, t) = 0.0
    rhs!(du, u, p, t) = fill!(du, 0.0)
    function bc(sol, p, t)
        calls[] += 1
        u = sol(first(t))
        return u[1] > 0 ? u .- 1 : 2 .* u .- 1
    end
    bc!(res, sol, p, t) = copyto!(res, bc(sol, p, t))
    n = 32
    for (iip, f, boundary) in ((true, rhs!, bc!), (false, rhs, bc))
        @testset "in-place = $iip" begin
            prob = BVProblem(f, boundary, ones(n), (0.0, 1.0))
            cache = init(prob, MIRK.MIRK4(); dt = 1 / 32, adaptive = false)
            trial = copy(cache.y₀_flat)
            nlprob = MIRK.__construct_problem(cache, trial, copy(cache.y₀))
            jac = copy(nlprob.f.jac_prototype)
            for (x, scale) in ((1.0, 1.0), (-1.0, 2.0))
                trial[1] = x
                calls[] = 0
                if iip
                    nlprob.f.jac(jac, trial, nlprob.p)
                else
                    jac = nlprob.f.jac(trial, nlprob.p)
                end
                @test calls[] <= 2
                @test jac[1:n, :] == sparse(1:n, 1:n, fill(scale, n), n, length(trial))
            end
        end
    end
end
