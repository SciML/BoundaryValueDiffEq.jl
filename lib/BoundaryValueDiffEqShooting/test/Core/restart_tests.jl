using BoundaryValueDiffEqShooting, Test
import SciMLBase
using OrdinaryDiffEqTsit5: Tsit5

@testset "Shooting boundary conditions respect ODE saving" begin
    rhs(u, p, t) = ones(eltype(u), 1)
    rhs!(du, u, p, t) = (du .= rhs(u, p, t); nothing)
    bc(sol, p, t) = [only(last(sol.u)) - 2]
    bc!(r, sol, p, t) = (r .= bc(sol, p, t); nothing)
    saveat = [0.0, 0.25, 0.5]
    for (f, boundary) in ((rhs!, bc!), (rhs, bc))
        prob = BVProblem(f, boundary, [1.7], (0.0, 1.0))
        for alg in (Shooting(Tsit5()), MultipleShooting(3, Tsit5()))
            @testset "$(nameof(typeof(alg))), inplace=$(SciMLBase.isinplace(prob))" begin
                sol = solve(prob, alg; odesolve_kwargs = (; save_end = false, saveat))
                @test sol.retcode == ReturnCode.Success
                @test sol.t == saveat
                @test abs(only(bc(sol, prob.p, sol.t))) < 1.0e-6
            end
        end
    end
end

@testset "Shooting preserves callback termination" begin
    rhs!(du, u, p, t) = (du[1] = 1.0; nothing)
    bc!(r, sol, p, t) = (r[1] = only(first(sol.u)) - 2; nothing)
    prob = BVProblem(rhs!, bc!, [1.7], (0.0, 1.0))
    callback = SciMLBase.DiscreteCallback(
        (u, t, integrator) -> t == 0.5, SciMLBase.terminate!; save_positions = (false, true)
    )
    for alg in (Shooting(Tsit5()), MultipleShooting(3, Tsit5()))
        @testset "$(nameof(typeof(alg)))" begin
            sol = solve(prob, alg; odesolve_kwargs = (; callback, tstops = [0.5]))
            resid = zeros(1)
            bc!(resid, sol, prob.p, sol.t)
            @test sol.retcode == ReturnCode.Terminated
            @test last(sol.t) == 0.5
            @test abs(only(resid)) < 1.0e-6
        end
    end
end

@testset "Multiple shooting retains the nonlinear iterate across grids" begin
    rhs!(du, u, p, t) = (fill!(du, 0.0); nothing)
    function bc!(r, sol, p, t)
        r[1] = sol.u[end][1]^2 - 2
        r[2] = sol.u[1][2] - 1
        return nothing
    end
    left!(r, u, p) = (r[1] = u[2] - 1; nothing)
    right!(r, u, p) = (r[1] = u[1]^2 - 2; nothing)
    tspan = (0.0, 1.0)
    problems = (
        BVProblem(rhs!, bc!, ones(2), tspan),
        TwoPointBVProblem(rhs!, (left!, right!), ones(2), tspan; bcresid_prototype = (zeros(1), zeros(1))),
    )
    for prob in problems
        sol = solve(
            prob, MultipleShooting(4, Tsit5(); nlsolve = NewtonRaphson(), grid_coarsening = [4, 2]);
            ensemblealg = EnsembleSerial(), nlsolve_kwargs = (; abstol = 1.0e-5, maxiters = 1),
        )
        @test sol.retcode == ReturnCode.Success
        @test first(sol.u)[1] ≈ sqrt(2) atol = 3.0e-6
    end
end

@testset "Shooting initialization preserves the supplied state" begin
    rhs!(du, u, p, t) = (du[1] = 1.0; nothing)
    bc!(r, sol, p, t) = (r[1] = sol.u[1][1] - 2; nothing)
    prob = BVProblem(rhs!, bc!, [2.0], (0.0, 1.0))
    ode_alg = Tsit5()
    odeprob = ODEProblem(rhs!, prob.u0, prob.tspan)
    odecache = init(odeprob, ode_alg; adaptive = false, dt = 0.25, maxiters = 1)
    guess, failed = BoundaryValueDiffEqShooting.__multiple_shooting_initialize!(
        Float64[], prob, MultipleShooting(4, ode_alg), Val(false), 4, odecache;
        verbose_spec = DEFAULT_VERBOSE,
    )
    @test guess == fill(2.0, 5)
    @test failed
end

struct WorseningShootingSolver <: SciMLBase.AbstractNonlinearAlgorithm
    called::Base.RefValue{Bool}
end

function SciMLBase.__solve(
        prob::SciMLBase.NonlinearProblem, alg::WorseningShootingSolver; kwargs...
    )
    alg.called[] = true
    u = fill(10.0, length(prob.u0))
    resid = prob.f(u, prob.p)
    return SciMLBase.build_solution(prob, alg, u, resid; retcode = ReturnCode.Failure)
end

function SciMLBase.__solve(
        prob::SciMLBase.NonlinearProblem{U, true}, alg::WorseningShootingSolver; kwargs...
    ) where {U}
    alg.called[] = true
    u = fill(10.0, length(prob.u0))
    resid = similar(prob.f.resid_prototype)
    prob.f(resid, u, prob.p)
    return SciMLBase.build_solution(prob, alg, u, resid; retcode = ReturnCode.Failure)
end

@testset "Shooting validates retry candidates" begin
    @testset "Failed nonlinear solves preserve the better seed" begin
        starting_nodes = [1.25]
        prob = SciMLBase.NonlinearProblem((u, p) -> u .- 1, copy(starting_nodes))
        nlsolve = WorseningShootingSolver(Ref(false))
        succeeded = BoundaryValueDiffEqShooting.__update_shooting_nodes!(
            starting_nodes, prob, MultipleShooting(4, Tsit5(); nlsolve);
            verbose_spec = DEFAULT_VERBOSE,
            nlsolve_kwargs = (;), optimize_kwargs = (;),
        )
        @test !succeeded
        @test nlsolve.called[]
        @test starting_nodes == [1.25]
    end

    @testset "Final shooting retains the better finite iterate" begin
        rhs!(du, u, p, t) = (du[1] = 0.0; nothing)
        bc!(r, sol, p, t) = (r[1] = sol.u[end][1] - 1.25; nothing)
        prob = BVProblem(rhs!, bc!, [1.25], (0.0, 1.0))
        nlsolve = WorseningShootingSolver(Ref(false))
        sol = BoundaryValueDiffEqShooting.__solve_shooting(
            prob, Shooting(Tsit5(); nlsolve); restart_guess = [2.0]
        )
        @test nlsolve.called[]
        @test sol.retcode == ReturnCode.Failure
        @test first(sol.u) == [1.25]
        @test sol.original.resid == [0.0]
    end

    @testset "Final shooting rejects two truncated trajectories" begin
        rhs!(du, u, p, t) = (du[1] = 1.0; nothing)
        bc!(r, sol, p, t) = (r[1] = sol.u[end][1] - 2; nothing)
        prob = BVProblem(rhs!, bc!, [2.0], (0.0, 1.0))
        nlsolve = WorseningShootingSolver(Ref(false))
        sol = BoundaryValueDiffEqShooting.__solve_shooting(
            prob, Shooting(Tsit5(); nlsolve); restart_guess = [1.0],
            odesolve_kwargs = (; adaptive = false, dt = 0.25, maxiters = 1),
        )
        @test !nlsolve.called[]
        @test sol.retcode == ReturnCode.InitialFailure
        @test sol.t == [0.0]
    end
end

@testset "Shooting samples supplied profiles at their coordinates" begin
    rhs!(du, u, p, t) = (du[1] = 0.0; nothing)
    bc!(r, sol, p, t) = (r[1] = sol.u[end][1] - 1; nothing)
    tspan = (0.0, 1.0)
    ode_alg = Tsit5()

    @testset "Callable guess is sampled on a new grid" begin
        sampled = Float64[]
        guess(p, t) = (push!(sampled, t); [1.0 + t^2])
        prob = BVProblem(rhs!, bc!, guess, tspan)
        sol = solve(
            prob, MultipleShooting(10, ode_alg; nlsolve = NewtonRaphson(), grid_coarsening = [3]);
            ensemblealg = EnsembleSerial(),
        )
        @test sol.retcode == ReturnCode.Success
        @test any(t -> t ≈ 1 / 3, sampled)
        @test any(t -> t ≈ 2 / 3, sampled)
    end

    @testset "Timestamped guesses use their sample times" begin
        times = [0.0, 0.1, 0.4, 0.7, 1.0]
        odeprob = ODEProblem(rhs!, [0.0], tspan)
        guess = SciMLBase.build_solution(odeprob, ode_alg, times, [[0.0], [1.0], [2.0], [3.0], [4.0]])
        prob = BVProblem(rhs!, bc!, guess, tspan)
        nodes = Float64[]
        values, failed = BoundaryValueDiffEqShooting.__multiple_shooting_initialize!(
            nodes, prob, MultipleShooting(4, ode_alg), Val(true), 4, nothing,
        )
        @test !failed
        @test nodes == collect(0.0:0.25:1.0)
        @test values[2] ≈ 1.5
    end
end

struct InvalidCoarseShootingSeed <: SciMLBase.AbstractNonlinearAlgorithm end

function SciMLBase.__solve(
        prob::SciMLBase.NonlinearProblem{U, true}, alg::InvalidCoarseShootingSeed; kwargs...
    ) where {U}
    u = copy(prob.u0)
    if length(u) == 10
        u[1:2:end] .= 2.0
    end
    return SciMLBase.build_solution(
        prob, alg, u, zero(prob.f.resid_prototype); retcode = ReturnCode.Success
    )
end

@testset "Shooting selects the retry seed before differentiation" begin
    function rhs!(du, u, p, t)
        if u[1] > 1.5
            eltype(u) == Float64 || error("Differentiated the invalid shooting seed")
            du[1] = NaN
        else
            du[1] = 0.0
        end
        du[2] = 0.0
        return nothing
    end
    function bc!(r, sol, p, t)
        r[1] = sol.u[1][1] - 1
        r[2] = sol.u[end][2] - 1
        return nothing
    end
    left!(r, u, p) = (r[1] = u[1] - 1; nothing)
    right!(r, u, p) = (r[1] = u[2] - 1; nothing)
    tspan = (0.0, 1.0)
    problems = (
        BVProblem(rhs!, bc!, ones(2), tspan),
        TwoPointBVProblem(rhs!, (left!, right!), ones(2), tspan; bcresid_prototype = (zeros(1), zeros(1))),
    )
    alg = MultipleShooting(4, Tsit5(); nlsolve = InvalidCoarseShootingSeed(), grid_coarsening = [4, 2])
    for prob in problems
        @testset "$(typeof(prob.problem_type))" begin
            sol = solve(prob, alg; ensemblealg = EnsembleSerial())
            @test sol.retcode == ReturnCode.Success
            @test first(sol.u) == ones(2)
        end
    end
end

struct TrackShootingSeed <: SciMLBase.AbstractNonlinearAlgorithm
    midpoint::Base.RefValue{Float64}
end

function SciMLBase.__solve(
        prob::SciMLBase.NonlinearProblem{U, true}, alg::TrackShootingSeed; kwargs...
    ) where {U}
    u = copy(prob.u0)
    if length(u) == 10
        u[1:2:end] .= 1:5
    elseif length(u) == 6
        alg.midpoint[] = u[3]
    end
    return SciMLBase.build_solution(
        prob, alg, u, zero(prob.f.resid_prototype); retcode = ReturnCode.Success
    )
end

@testset "Shooting skips a grid when both guesses fail" begin
    rhs!(du, u, p, t) = (fill!(du, 0.0); nothing)
    function bc!(r, sol, p, t)
        r[1] = sol.u[1][2] - 1
        r[2] = any(==(1 / 3), sol.t) ? Inf : sol.u[end][1] - 5
        return nothing
    end
    nlsolve = TrackShootingSeed(Ref(NaN))
    prob = BVProblem(rhs!, bc!, ones(2), (0.0, 1.0))
    alg = MultipleShooting(4, Tsit5(); nlsolve, grid_coarsening = [4, 3, 2])
    solve(prob, alg; ensemblealg = EnsembleSerial(), odesolve_kwargs = (; adaptive = false, dt = 0.1))
    @test nlsolve.midpoint[] == 3.0
end

struct BothFailShootingSolver <: SciMLBase.AbstractNonlinearAlgorithm
    seeds::Vector{Vector{Float64}}
    final_u0::Base.RefValue{Float64}
    second_iterate::Float64
end

function SciMLBase.__solve(
        prob::SciMLBase.NonlinearProblem{U, true}, alg::BothFailShootingSolver; kwargs...
    ) where {U}
    if length(prob.u0) == 1
        alg.final_u0[] = only(prob.u0)
        resid = similar(prob.f.resid_prototype)
        prob.f(resid, prob.u0, prob.p)
        return SciMLBase.build_solution(prob, alg, copy(prob.u0), resid; retcode = ReturnCode.Failure)
    end
    push!(alg.seeds, copy(prob.u0))
    u = length(alg.seeds) == 1 ? fill(5.0, length(prob.u0)) : fill(alg.second_iterate, length(prob.u0))
    resid = similar(prob.f.resid_prototype)
    prob.f(resid, u, prob.p)
    return SciMLBase.build_solution(prob, alg, u, resid; retcode = ReturnCode.Failure)
end

@testset "MultipleShooting recovers from a failed whole-span initialization" begin
    rhs!(du, u, p, t) = (du[1] = u[1]^2; nothing)
    bc!(r, sol, p, t) = (r[1] = only(first(sol.u)) - 0.2; nothing)
    alg = MultipleShooting(2, Tsit5(); grid_coarsening = false)
    odesolve_kwargs = (; abstol = 1.0e-9, reltol = 1.0e-9)
    for u0 in ([2.2], [2.0])
        sol = solve(BVProblem(rhs!, bc!, u0, (0.0, 1.0)), alg; odesolve_kwargs)
        @test sol.retcode == ReturnCode.Success
        @test last(sol.t) == 1.0
        @test maximum(abs(only(u) - 0.2 / (1 - 0.2t)) for (u, t) in zip(sol.u, sol.t)) < 1.0e-6
    end

    function plateau_response(x)
        x <= 0.2 && return 20 * (x - 0.2)
        x >= 0.3 && return one(x)
        return 1 - ((x - 0.3) / 0.1)^2
    end
    plateau_bc!(r, s, p, t) = (r[1] = plateau_response(only(first(s.u))); nothing)
    plateau_prob = BVProblem(rhs!, plateau_bc!, [1.2], (0.0, 1.0))
    plateau_sol = solve(plateau_prob, alg; ensemblealg = EnsembleSerial(), odesolve_kwargs)
    @test plateau_sol.retcode == ReturnCode.Success
    @test last(plateau_sol.t) == 1.0
    @test maximum(abs(only(u) - 0.2 / (1 - 0.2t)) for (u, t) in zip(plateau_sol.u, plateau_sol.t)) < 1.0e-6

    function tp_rhs!(du, u, p, t)
        du[1] = u[1]^2
        du[2] = 0.0
        return nothing
    end
    tp_left!(r, u, p) = (r[1] = plateau_response(u[1]); nothing)
    tp_right!(r, u, p) = (r[1] = u[2] - 1; nothing)
    tp_prob = TwoPointBVProblem(
        tp_rhs!, (tp_left!, tp_right!), [1.2, 1.0], (0.0, 1.0);
        bcresid_prototype = (zeros(1), zeros(1))
    )
    tp_sol = solve(tp_prob, alg; ensemblealg = EnsembleSerial(), odesolve_kwargs)
    @test tp_sol.retcode == ReturnCode.Success
    @test last(tp_sol.t) == 1.0
    @test maximum(abs(u[1] - 0.2 / (1 - 0.2t)) for (u, t) in zip(tp_sol.u, tp_sol.t)) < 1.0e-6
    @test all(u -> isapprox(u[2], 1.0; atol = 1.0e-6), tp_sol.u)

    fail_bc!(r, s, p, t) = (r[1] = only(first(s.u)) - 0.5; nothing)
    fail_prob = BVProblem(rhs!, fail_bc!, [1.2], (0.0, 1.0))
    for (second_iterate, expected_u0) in ((0.25, 0.25), (5.0, 0.0))
        nlsolve = BothFailShootingSolver(Vector{Float64}[], Ref(NaN), second_iterate)
        fail_alg = MultipleShooting(2, Tsit5(); nlsolve, grid_coarsening = false)
        fail_sol = solve(fail_prob, fail_alg; ensemblealg = EnsembleSerial(), odesolve_kwargs)
        @test !SciMLBase.successful_retcode(fail_sol)
        @test nlsolve.seeds == [zeros(3), fill(1.2, 3)]
        @test nlsolve.final_u0[] ≈ expected_u0
    end
end
