using BoundaryValueDiffEqFIRK: AutoFiniteDiff, BVPJacobianAlgorithm, RadauIIa5
using SciMLBase: ODEProblem, ReturnCode, TwoPointBVProblem, build_solution, init, remake, solve
using Test

module DocumentedFIRKWorkflow

    using BoundaryValueDiffEqFIRK

    const FIRK = BoundaryValueDiffEqFIRK

    function solve_documented_problems()
        function f!(du, u, p, t)
            du[1] = u[2]
            du[2] = 0
            return nothing
        end

        function bc!(residual, u, p, t)
            residual[1] = u(0.0)[1] - 1
            residual[2] = u(1.0)[1]
            return nothing
        end

        prob = BVProblem(f!, bc!, [1.0, -1.0], (0.0, 1.0); nlls = Val(false))
        sol = solve(prob, RadauIIa5(); dt = 0.2, abstol = 1.0e-8)

        function bca!(residual, u, p)
            residual[1] = u[1] - 1
            return nothing
        end

        function bcb!(residual, u, p)
            residual[1] = u[1]
            return nothing
        end

        two_point_prob = TwoPointBVProblem(
            f!, (bca!, bcb!), [1.0, -1.0], (0.0, 1.0);
            bcresid_prototype = (zeros(1), zeros(1)), nlls = Val(false)
        )
        two_point_sol = solve(two_point_prob, RadauIIa5(); dt = 0.2, abstol = 1.0e-8)

        return sol, two_point_sol
    end

end


@testset "Documented FIRK public facade" begin
    firk_algorithms = Set(
        [
            :RadauIIa1, :RadauIIa2, :RadauIIa3, :RadauIIa5, :RadauIIa7,
            :LobattoIIIa2, :LobattoIIIa3, :LobattoIIIa4, :LobattoIIIa5,
            :LobattoIIIb2, :LobattoIIIb3, :LobattoIIIb4, :LobattoIIIb5,
            :LobattoIIIc2, :LobattoIIIc3, :LobattoIIIc4, :LobattoIIIc5,
        ]
    )
    # Only the names the package owns; the rest of `names` is the reexported API
    # documented elsewhere, pinned against `FIRK_REEXPORTS` by test/qa/qa.jl.
    owned = Set(
        filter(names(DocumentedFIRKWorkflow.FIRK)) do name
            which(DocumentedFIRKWorkflow.FIRK, name) === DocumentedFIRKWorkflow.FIRK
        end
    )
    delete!(owned, nameof(DocumentedFIRKWorkflow.FIRK))

    @test owned == firk_algorithms

    # The names the workflow module above spells unqualified have to reach it from
    # `using BoundaryValueDiffEqFIRK` alone.
    documented_facade = [:BVProblem, :TwoPointBVProblem, :solve]
    @test all(name -> isdefined(DocumentedFIRKWorkflow, name), documented_facade)

    sol, two_point_sol = DocumentedFIRKWorkflow.solve_documented_problems()
    @test isapprox(sol(0.0)[1], 1.0; atol = 1.0e-6)
    @test isapprox(sol(1.0)[1], 0.0; atol = 1.0e-6)
    @test isapprox(two_point_sol(0.0)[1], 1.0; atol = 1.0e-6)
    @test isapprox(two_point_sol(1.0)[1], 0.0; atol = 1.0e-6)
end

@testset "Parameter tuning with an ODESolution guess mesh" begin
    tspan = (0.0, 1.0)
    f!(du, u, p, t) = (du[1] = p[1])
    bca!(res, u, p) = (res[1] = u[1] - 1)
    bcb!(res, u, p) = (res[1] = u[1] - 3)
    p = [1.0]
    ode = ODEProblem(f!, [1.0], tspan, p)
    ts = [0.0, 0.25, 0.25, 0.5, 1.0]
    guess = build_solution(ode, nothing, ts, [[1 + t] for t in ts])
    bvp = TwoPointBVProblem(
        f!, (bca!, bcb!), guess, tspan, p;
        bcresid_prototype = (zeros(1), zeros(1)), tune_parameters = true
    )

    @testset "nested_nlsolve = $nested" for nested in (true, false)
        alg = RadauIIa5(; nested_nlsolve = nested)
        @test_throws ArgumentError("The ODESolution initial guess must have at least two strictly increasing saved times.") init(bvp, alg)

        @testset "$(length(ts)) saved times with $op" for ts in (Float64[], [0.0]), op in (init, solve)
            short_guess = build_solution(ode, nothing, ts, Vector{Float64}[[1 + t] for t in ts])
            short_bvp = remake(bvp; u0 = short_guess)
            @test_throws ArgumentError("The ODESolution initial guess must have at least two strictly increasing saved times.") op(short_bvp, alg)
        end

        ts = [0.0, 0.25, 0.5, 1.0]
        valid_guess = build_solution(ode, nothing, ts, [[1 + t] for t in ts])
        valid_bvp = remake(bvp; u0 = valid_guess)
        sol = solve(valid_bvp, alg)
        @test sol.retcode == ReturnCode.Success
        @test sol.prob.p ≈ [2.0]
        @testset "Interpolation at $t" for t in (0.0, 0.125, 1.0)
            @test sol(t) ≈ [1 + 2t]
            @test sol(t, Val{1}) ≈ [2.0]
        end

        @testset "Finite-difference interpolation" begin
            fd_alg = RadauIIa5(; nested_nlsolve = nested, jac_alg = BVPJacobianAlgorithm(AutoFiniteDiff()))
            fd_sol = solve(valid_bvp, fd_alg)
            @test fd_sol.retcode == ReturnCode.Success
            @test fd_sol.prob.p ≈ [2.0]
            @test fd_sol(0.125) ≈ [1.25]
            @test fd_sol(0.125, Val{1}) ≈ [2.0]
        end
    end
end

@testset "Tuned FIRK RHS receives state-only buffers" begin
    tspan = (0.0, 1.0)
    f!(du, u, p, t) = (du[1] = p[1] * max(length(u), length(du)))
    bca!(res, u, p) = (res[1] = u[1] - 1)
    bcb!(res, u, p) = (res[1] = u[1] - 3)
    p = [1.25]
    ode = ODEProblem(f!, [1.0], tspan, p)
    ts = [0.0, 0.25, 0.5, 1.0]
    guess = build_solution(ode, nothing, ts, [[1 + t] for t in ts])
    prob = TwoPointBVProblem(
        f!, (bca!, bcb!), guess, tspan, p;
        bcresid_prototype = (zeros(1), zeros(1)), tune_parameters = true
    )

    @testset "nested_nlsolve = $nested" for nested in (true, false)
        sol = solve(prob, RadauIIa5(; nested_nlsolve = nested))
        @test sol.retcode == ReturnCode.Success
        @test sol.prob.p ≈ [2.0]
    end
end
