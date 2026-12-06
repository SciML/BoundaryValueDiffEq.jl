using BoundaryValueDiffEq
using BoundaryValueDiffEqMIRK: NewtonRaphson
using LinearAlgebra: norm
using Test

@testset "Adaptive retry tolerates an out-of-domain fallback guess" begin
    for (alg, a, weight, abstol) in (
            (MIRK4(), 1.0, 1.0, 1.0e-5),
            (RadauIIa3(; nested_nlsolve = true, max_num_subintervals = 32), 0.1, 0.01, 1.0e-4),
        )
        @testset "$(nameof(typeof(alg)))" begin
            exact(t) = 1 + a * t^5
            function rhs!(du, u, p, t)
                du[1] = 5a * t^4 + weight * log(u[1] / exact(t))
                return nothing
            end
            bc!(r, sol, p, t) = (r[1] = only(sol(0.0)) - 1; nothing)
            guess(p, t) = [exact(t) - 3sinpi(2t)^2]
            prob = BVProblem(rhs!, bc!, guess, (0.0, 1.0))
            sol = solve(prob, alg; dt = 0.5, abstol)
            @test successful_retcode(sol)
            @test length(sol.t) > 3
            @test maximum(t -> abs(only(sol(t)) - exact(t)), 0.0:0.01:1.0) < abstol
        end
    end
end

@testset "Adaptive retry keeps a finite profile" begin
    function rhs!(du, u, p, t)
        du[1] = inv(u[1])
        du[2] = zero(u[2])
        return nothing
    end
    left!(res, u, p) = (res[1] = u[1] - 1; nothing)
    right!(res, u, p) = (res[1] = u[2] - 1; nothing)
    sample_times = Float64[]
    function guess(p, t)
        push!(sample_times, t)
        return [10.0 + t, 2.0]
    end
    prob = TwoPointBVProblem(
        rhs!, (left!, right!), guess, (0.0, 1.0);
        bcresid_prototype = (zeros(1), zeros(1))
    )
    alg = MIRK4(; nlsolve = NewtonRaphson(), max_num_subintervals = 8)
    nlsolve_kwargs = (; abstol = 1.0e-8, maxiters = 1)
    sol = solve(prob, alg; dt = 0.25, nlsolve_kwargs)
    @test length(sol.t) == 9
    @test all(u -> isfinite(u[1]) && u[1] > 0, sol.u)
    @test all(isfinite, sol.original.resid)
    @test 0.125 in sample_times
    cold = solve(prob, alg; dt = 0.125, adaptive = false, nlsolve_kwargs)
    @test norm(sol.original.resid, Inf) < norm(cold.original.resid, Inf)
end

@testset "MIRK retries the user guess on the refined mesh" begin
    rhs!(du, u, p, t) = (du[1] = 0; nothing)
    function bc!(res, u, p, mesh)
        value = first(u)[1]
        shift = value - 2
        res[1] = length(mesh) == 3 ? value^3 - 2 :
            (value - 3) * (1 - 11.5 * shift^2 - 15.5 * shift^3)
        return nothing
    end
    prob = BVProblem(BVPFunction(rhs!, bc!; bcresid_prototype = zeros(1)), [2.0], (0.0, 1.0))
    alg = MIRK4(; nlsolve = NewtonRaphson(), max_num_subintervals = 4)
    sol = solve(prob, alg; dt = 0.5, nlsolve_kwargs = (; abstol = 1.0e-8, maxiters = 1))
    @test successful_retcode(sol)
    @test length(sol.t) == 5
    @test all(u -> u ≈ [3.0], sol.u)
end

@testset "Unusable refined guesses preserve the coarse solution" begin
    function rhs!(du, u, p, t)
        du[1] = 1
        return nothing
    end
    function bc!(res, u, p, t)
        res[1] = length(t) > 5 ? NaN : first(u)[1]^2 - 1
        return nothing
    end
    guess(p, t) = [2.0 + t]
    prob = BVProblem(BVPFunction(rhs!, bc!; bcresid_prototype = zeros(1)), guess, (0.0, 1.0))
    alg = MIRK4(; nlsolve = NewtonRaphson(), max_num_subintervals = 8)
    nlsolve_kwargs = (; abstol = 1.0e-8, maxiters = 1)
    coarse = solve(prob, alg; dt = 0.25, adaptive = false, nlsolve_kwargs)
    sol = solve(prob, alg; dt = 0.25, nlsolve_kwargs)
    @test sol.retcode == coarse.retcode == ReturnCode.MaxIters
    @test sol.t == coarse.t
    @test sol.u ≈ coarse.u
    @test sol(0.125)[1] ≈ first(coarse.u)[1] + 0.125
end

@testset "MIRK auxiliary estimates preserve the coarse solution" begin
    function zero_rhs!(du, u, p, t)
        fill!(du, 0)
        return nothing
    end
    function bc!(res, u, p, mesh)
        y = u(first(mesh))
        res[1] = y[1] - 1
        δ = y[2] - 2
        res[2] = length(mesh) == 3 ? δ : δ^3 + δ - 2
        return nothing
    end
    prob = BVProblem(zero_rhs!, bc!, [1.0, 2.0], (0.0, 1.0))
    alg = MIRK4(; nlsolve = NewtonRaphson())
    global_error = GlobalErrorControl(; method = REErrorControl())
    for controller in (
            global_error, SequentialErrorControl(; global_error), HybridErrorControl(; global_error),
        )
        sol = solve(prob, alg; dt = 0.5, controller, nlsolve_kwargs = (; maxiters = 1))
        @test sol.retcode == ReturnCode.MaxIters
        @test length(sol.t) == 3
        @test sol(0.25) ≈ [1.0, 2.0]
    end

    rhs!(du, u, p, t) = (du[1] = t^4; nothing)
    left!(res, u, p, mesh) = (res[1] = u(first(mesh))[1] - 1; nothing)
    ho_prob = BVProblem(rhs!, left!, [1.0], (0.0, 1.0))
    options = (; dt = 0.5, nlsolve_kwargs = (; abstol = 1.0e-12))
    coarse = solve(ho_prob, alg; options..., adaptive = false)
    ho = solve(ho_prob, alg; options..., controller = GlobalErrorControl(), abstol = 0.1)
    @test successful_retcode(ho)
    @test abs(last(coarse.u)[1] - 1.2) > 1.0e-6
    @test ho.u ≈ coarse.u
    @test ho(1.0) ≈ last(coarse.u)
end

@testset "Nonfinite coarse defect triggers a real retry" begin
    function rhs!(du, u, samples, t)
        du[1] = t in samples ? NaN : 1.0
        du[2] = 0.0
        return nothing
    end
    left!(r, u, p) = (r[1] = u[1] - 1; nothing)
    right!(r, u, p) = (r[1] = u[2] - 2; nothing)
    dt = 0.25
    samples = (0.226 * dt,)
    prob = TwoPointBVProblem(
        rhs!, (left!, right!), [1.0, 2.0], (0.0, 1.0), samples;
        bcresid_prototype = (zeros(1), zeros(1))
    )
    sol = solve(prob, MIRK4(max_num_subintervals = 8); dt)
    @test sol.retcode == ReturnCode.Success
    @test length(sol.t) == 9
    @test length(sol.original.u) == 2length(sol.t)
    @test last(sol.u) ≈ [2.0, 2.0]
end

@testset "Richardson error control accepts a successful auxiliary solve" begin
    rhs!(du, u, p, t) = (du[1] = 5t^4; nothing)
    bc!(res, u, p, t) = (res[1] = only(u(0.0)) - 1; nothing)
    prob = BVProblem(rhs!, bc!, [1.0], (0.0, 1.0))
    alg = MIRK4(; max_num_subintervals = 2)
    global_error = GlobalErrorControl(; method = REErrorControl())
    defect = DefectControl(; defect_threshold = 0.1)
    for controller in (
            global_error, SequentialErrorControl(; defect, global_error),
            HybridErrorControl(; defect, global_error),
        )
        sol = solve(prob, alg; dt = 0.5, abstol = 0.01, controller)
        @test successful_retcode(sol)
        @test sol.t == [0.0, 0.5, 1.0]
        @test maximum(t -> abs(only(sol(t)) - 1 - t^5), 0.0:0.01:1.0) < 0.01
    end
end

@testset "MIRK restarts a stationary seed from zero" begin
    rhs!(du, u, p, t) = (du[1] = 0; nothing)
    bc!(res, u, p, t) = (res[1] = (only(u(0.0)) - 1)^2 - 0.75; nothing)
    alg = MIRK4(; nlsolve = NewtonRaphson(), max_num_subintervals = 4)
    nlsolve_kwargs = (; abstol = 1.0e-8, maxiters = 8)
    for u0 in ([1.0], [0.9999999])
        prob = BVProblem(rhs!, bc!, u0, (0.0, 1.0))
        sol = solve(prob, alg; dt = 0.5, abstol = 1.0e-8, nlsolve_kwargs)
        @test successful_retcode(sol)
        @test abs((only(sol(0.0)) - 1)^2 - 0.75) < 1.0e-8
    end
end
