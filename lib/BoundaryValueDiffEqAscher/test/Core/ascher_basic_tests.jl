using BoundaryValueDiffEqAscher
using Test

@testset "Public API" begin
    # Only the names this package owns; the rest of `names` is the reexported API
    # documented elsewhere, pinned against `ASCHER_REEXPORTS` by test/qa/qa.jl.
    owned = filter(names(BoundaryValueDiffEqAscher)) do name
        which(BoundaryValueDiffEqAscher, name) === BoundaryValueDiffEqAscher
    end
    @test Set(owned) == Set(
        (
            :Ascher1,
            :Ascher2,
            :Ascher3,
            :Ascher4,
            :Ascher5,
            :Ascher6,
            :Ascher7,
            :BoundaryValueDiffEqAscher,
        )
    )
end

@testset "Repeated solve! on an adaptive cache" begin
    using BoundaryValueDiffEqAscher, SciMLBase
    using LinearAlgebra: Diagonal
    f(u, p, t) = [t^2, (u[2] - 1)^3 + (u[2] - 1)]
    kwargs = (; mass_matrix = Diagonal([1.0, 0.0]))
    standard = BVProblem(
        BVPFunction(f, (u, p, t) -> [u(0.0)[1] - 2]; bcresid_prototype = zeros(1), kwargs...),
        [2.0, 1.0], (0.0, 1.0); nlls = Val(false)
    )
    twopoint = TwoPointBVProblem(
        BVPFunction(
            f, ((u, p) -> [u[1] - 2], (u, p) -> Float64[]); twopoint = Val(true),
            bcresid_prototype = (zeros(1), zeros(0)), kwargs...
        ),
        [2.0, 1.0], (0.0, 1.0); nlls = Val(false)
    )
    # Ascher1 is midpoint collocation, so the nodal values are midpoint-rule sums
    midpoint_rule(mesh) = cumsum([2.0; diff(mesh) .* (mesh[1:(end - 1)] .+ diff(mesh) ./ 2) .^ 2])

    @testset "$(nameof(typeof(prob.problem_type)))" for prob in (standard, twopoint)
        alg = Ascher1(; nlsolve = NewtonRaphson())
        cache = init(prob, alg; dt = 0.5, abstol = 1.0, nlsolve_kwargs = (; abstol = 1.0e-12))
        # Each converged solve! leaves the cache on the halved error-estimation mesh
        meshes = [collect(range(0.0, 1.0; length = n + 1)) for n in (2, 4, 8)]
        sols = [solve!(cache) for _ in meshes]
        for (sol, mesh) in zip(sols, meshes)
            @test successful_retcode(sol)
            @test sol.t == mesh
            @test first.(sol.u) ≈ midpoint_rule(mesh)
            @test all(u -> u[2] ≈ 1, sol.u)
        end
    end
end

# Standard test BVDAE problem from the URI M. ASCHER and RAYMOND J. SPITERI paper
@testset "Test Ascher solver on example problem 1" begin
    using BoundaryValueDiffEqAscher, SciMLBase
    function f1!(du, u, p, t)
        e = 2.7
        du[1] = (1 + u[2] - sin(t)) * u[4] + cos(t)
        du[2] = cos(t)
        du[3] = u[4]
        du[4] = (u[1] - sin(t)) * (u[4] - e^t)
    end
    function f1(u, p, t)
        e = 2.7
        return [
            (1 + u[2] - sin(t)) * u[4] + cos(t), cos(t),
            u[4], (u[1] - sin(t)) * (u[4] - e^t),
        ]
    end
    function bc1!(res, u, p, t)
        res[1] = u(0.0)[1]
        res[2] = u(0.0)[3] - 1
        res[3] = u(1.0)[2] - sin(1.0)
    end
    function bc1(u, p, t)
        return [u(0.0)[1], u(0.0)[3] - 1, u(1.0)[2] - sin(1.0)]
    end
    function bca1!(res, ua, p)
        res[1] = ua[1]
        res[2] = ua[3] - 1
    end
    function bcb1!(res, ub, p)
        res[1] = ub[2] - sin(1.0)
    end
    function bca1(ua, p)
        return [ua[1], ua[3] - 1]
    end
    function bcb1(ub, p)
        return [ub[2] - sin(1.0)]
    end
    function f1_analytic(u, p, t)
        return [sin(t), sin(t), 1.0, 0.0]
    end
    u01 = [0.0, 0.0, 0.0, 0.0]
    tspan1 = (0.0, 1.0)
    fun_iip = ODEFunction(
        f1!, analytic = f1_analytic, mass_matrix = [
            1 0 0 0; 0 1 0 0;
            0 0 1 0; 0 0 0 0
        ]
    )
    fun_oop = ODEFunction(
        f1, analytic = f1_analytic, mass_matrix = [
            1 0 0 0; 0 1 0 0;
            0 0 1 0; 0 0 0 0
        ]
    )
    prob_iip = BVProblem(fun_iip, bc1!, u01, tspan1)
    prob_oop = BVProblem(fun_oop, bc1, u01, tspan1)
    tpprob_iip = TwoPointBVProblem(
        fun_iip, (bca1!, bcb1!), u01, tspan1, bcresid_prototype = (zeros(2), zeros(1))
    )
    tpprob_oop = TwoPointBVProblem(
        fun_oop, (bca1, bcb1), u01, tspan1, bcresid_prototype = (zeros(2), zeros(1))
    )
    prob1Arr = [prob_iip, prob_oop, tpprob_iip, tpprob_oop]
    SOLVERS = [
        alg()
            for alg in (Ascher1, Ascher2, Ascher3, Ascher4, Ascher5, Ascher6, Ascher7)
    ]
    for i in 1:4
        for stage in (3, 4, 5, 6, 7)
            sol = solve(prob1Arr[i], SOLVERS[stage], dt = 0.01)
            @test SciMLBase.successful_retcode(sol)
            @test sol.errors[:final] < 1.0e-4
        end
    end
end

### Another BVDAE problem ###
# Comes from "Boundary value problems for differential-algebraic equations"
# by Leonid V. Kalachev and Robert E. O'Malley
@testset "Test Ascher solver on example problem 2" begin
    using BoundaryValueDiffEqAscher, SciMLBase

    function f2!(du, u, p, t)
        du[1] = u[2] + u[3] + u[5] + 1
        du[2] = u[2] + u[4]
        du[3] = u[1] + u[5]
        du[4] = u[1] + u[2] + 1
        du[5] = u[1] + u[3]
    end

    function f2(u, p, t)
        return [
            u[2] + u[3] + u[5] + 1, u[2] + u[4], u[1] + u[5], u[1] + u[2] + 1, u[1] + u[3],
        ]
    end

    function bc2!(res, u, p, t)
        res[1] = u(0.0)[1] + 1
        res[2] = u(1.0)[2] + 2
        res[3] = u(1.0)[3] - 1
    end
    function bc2(u, p, t)
        return [u(0.0)[1] + 1, u(1.0)[2] + 2, u(1.0)[3] - 1]
    end
    u02 = [0.0, 0.0, 0.0, 0.0, 0.0]
    tspan2 = (0.0, 1.0)
    fun2_iip = BVPFunction(
        f2!, bc2!, mass_matrix = [
            1 0 0 0 0; 0 1 0 0 0; 0 0 1 0 0;
            0 0 0 0 0; 0 0 0 0 0
        ]
    )
    fun2_oop = BVPFunction(
        f2, bc2, mass_matrix = [
            1 0 0 0 0; 0 1 0 0 0; 0 0 1 0 0;
            0 0 0 0 0; 0 0 0 0 0
        ]
    )
    prob2_iip = BVProblem(fun2_iip, u02, tspan2)
    prob2_oop = BVProblem(fun2_oop, u02, tspan2)
    prob2Arr = [prob2_iip, prob2_oop]
    SOLVERS = [
        alg()
            for alg in (Ascher1, Ascher2, Ascher3, Ascher4, Ascher5, Ascher6, Ascher7)
    ]
    for i in 1:2
        for stage in (2, 4, 5, 6)
            sol = solve(prob2Arr[i], SOLVERS[stage], dt = 0.01, adaptive = false)
            @test SciMLBase.successful_retcode(sol)
        end
    end
end

@testset "Test Ascher solver on example problem 3" begin
    using BoundaryValueDiffEqAscher, SciMLBase
    function f3!(du, u, p, t)
        du[1] = -u[3]
        du[2] = -u[3]
        du[3] = u[2] - sin(t - 1)
    end
    function f3(u, p, t)
        return [-u[3], -u[3], u[2] - sin(t - 1)]
    end
    function bc3!(res, u, p, t)
        res[1] = u(1.0)[1]
        res[2] = u(1.0)[2]
    end
    function bc3(u, p, t)
        return [u(1.0)[1], u(1.0)[2]]
    end
    function f3_analytic(u, p, t)
        return [sin(t - 1), sin(t - 1), -cos(t - 1)]
    end
    u03 = [0.0, 0.0, 0.0]
    tspan3 = (0.0, 1.0)
    fun_iip = ODEFunction(f3!, analytic = f3_analytic, mass_matrix = [1 0 0; 0 1 0; 0 0 0])
    fun_oop = ODEFunction(f3, analytic = f3_analytic, mass_matrix = [1 0 0; 0 1 0; 0 0 0])
    prob_iip = BVProblem(fun_iip, bc3!, u03, tspan3)
    prob_oop = BVProblem(fun_oop, bc3, u03, tspan3)
    prob3Arr = [prob_iip, prob_oop]
    SOLVERS = [
        alg()
            for alg in (Ascher1, Ascher2, Ascher3, Ascher4, Ascher5, Ascher6, Ascher7)
    ]
    for i in 1:2
        for stage in (2, 3, 4, 5, 6, 7)
            sol = solve(prob3Arr[i], SOLVERS[stage], dt = 0.01)
            @test SciMLBase.successful_retcode(sol)
        end
    end
end

@testset "Parameterized bc! receives p in Ascher4 bc jacobian" begin
    using BoundaryValueDiffEqAscher, SciMLBase

    struct AscherBCParams
        epsilon::Float64
        x1_left::Float64
    end

    function f_param!(du, u, p, t)
        du[1] = (p.epsilon + u[2] - sin(t)) * u[4] + cos(t)
        du[2] = cos(t)
        du[3] = u[4]
        du[4] = (u[1] - sin(t)) * (u[4] - exp(t))
    end

    function bc_param!(res, u, p, t)
        res[1] = u(0.0)[1] - p.x1_left
        res[2] = u(0.0)[3] - 1
        res[3] = u(1.0)[2] - sin(1.0)
    end

    function bca_param!(res, ua, p)
        res[1] = ua[1] - p.x1_left
        res[2] = ua[3] - 1
    end
    function bcb_param!(res, ub, p)
        res[1] = ub[2] - sin(1.0)
    end

    function f_param_analytic(u, p, t)
        return [sin(t), sin(t), 1.0, 0.0]
    end

    u0 = [0.0, 0.0, 0.0, 0.0]
    tspan = (0.0, 1.0)
    p = AscherBCParams(1.0, 0.0)
    mass_matrix = [1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 0]
    alg = Ascher4()
    fun = BVPFunction(f_param!, bc_param!; analytic = f_param_analytic, mass_matrix)
    prob = BVProblem(fun, u0, tspan, p)
    sol = solve(prob, alg; dt = 0.01)
    @test SciMLBase.successful_retcode(sol)
    @test sol.errors[:final] < 1.0e-4

    fun_tp = ODEFunction(f_param!; analytic = f_param_analytic, mass_matrix)
    tpprob = TwoPointBVProblem(
        fun_tp, (bca_param!, bcb_param!), u0, tspan, p;
        bcresid_prototype = (zeros(2), zeros(1)),
    )
    tpsol = solve(tpprob, alg; dt = 0.01)
    @test SciMLBase.successful_retcode(tpsol)
    @test tpsol.errors[:final] < 1.0e-4
end

# Callbacks singular at zero: every residual and Jacobian evaluation, including the
# error-estimation solve on the halved mesh, must start from the supplied guess.
@testset "Ascher callbacks never see the zero state (#621), adaptive = $adaptive" for adaptive in (false, true)
    function f_nonzero!(du, u, p, t)
        any(iszero, u) && error("f! was evaluated at a zero component")
        du[1] = 1 / u[1] - 1
        du[2] = 1 / u[2] - 1
        return nothing
    end
    function bc_nonzero!(res, u, p, t)
        ua, ub = u(0.0), u(1.0)
        (iszero(ua[1]) || iszero(ub[2])) && error("bc! was evaluated at a zero component")
        res[1] = 1 / ua[1] - 1
        res[2] = 1 / ub[2] - 1
        return nothing
    end
    fun = BVPFunction(f_nonzero!, bc_nonzero!; mass_matrix = Float64[1 0; 0 1])
    prob = BVProblem(fun, [1.0, 1.0], (0.0, 1.0))
    sol = solve(prob, Ascher4(); dt = 0.1, adaptive)
    @test SciMLBase.successful_retcode(sol)
    @test all(u -> u ≈ [1.0, 1.0], sol.u)

    function f621!(du, u, p, t)
        iszero(u[1]) && error("f! was evaluated at u[1] = 0")
        du[1] = 1 / u[1] - 1
        return nothing
    end
    function bc621!(res, u, p, t)
        ub = u(1.0)
        iszero(ub[1]) && error("bc! was evaluated at u[1] = 0")
        res[1] = 1 / ub[1] - 1
        return nothing
    end
    fun = BVPFunction(f621!, bc621!; mass_matrix = ones(1, 1))
    prob = BVProblem(fun, [1.0], (0.0, 1.0))
    sol = solve(prob, Ascher4(); dt = 0.01, adaptive)
    @test SciMLBase.successful_retcode(sol)
    @test all(u -> u ≈ [1.0], sol.u)
end

@testset "Ascher one-state problem with a left boundary condition, adaptive = $adaptive" for adaptive in (false, true)
    fun = BVPFunction(
        (du, u, p, t) -> (du[1] = -u[1]), (res, u, p, t) -> (res[1] = u(0.0)[1] - 1);
        mass_matrix = ones(1, 1)
    )
    prob = BVProblem(fun, [0.5], (0.0, 1.0))
    sol = solve(prob, Ascher4(); dt = 0.1, adaptive)
    @test SciMLBase.successful_retcode(sol)
    @test maximum(abs(sol.u[i][1] - exp(-sol.t[i])) for i in eachindex(sol.t)) < 1.0e-4
end

@testset "Ascher vector-of-arrays guess of length $L, adaptive = $adaptive" for L in (5, 11, 37), adaptive in (false, true)
    function f3!(du, u, p, t)
        du[1] = -u[3]
        du[2] = -u[3]
        du[3] = u[2] - sin(t - 1)
        return nothing
    end
    function bc3!(res, u, p, t)
        res[1] = u(1.0)[1]
        res[2] = u(1.0)[2]
        return nothing
    end
    f3_analytic(t) = [sin(t - 1), sin(t - 1), -cos(t - 1)]
    guess = [f3_analytic(t) for t in range(0.0, 1.0; length = L)]
    fun = ODEFunction(f3!; mass_matrix = [1 0 0; 0 1 0; 0 0 0])
    prob = BVProblem(fun, bc3!, guess, (0.0, 1.0))
    sol = solve(prob, Ascher4(); dt = 0.01, adaptive)
    @test SciMLBase.successful_retcode(sol)
    @test length(sol.t) == 101
    @test maximum(
        maximum(abs, sol.u[i] .- f3_analytic(sol.t[i])) for i in eachindex(sol.t)
    ) < 1.0e-4
end

@testset "Ascher singleton guesses" begin
    using RecursiveArrayTools: VectorOfArray
    f!(du, u, p, t) = (du[1] = 0; du[2] = u[1]; nothing)
    function bc!(res, u, p, t)
        res[1] = u(0.0)[1] - 1
        res[2] = u(1.0)[2] - 1
        return nothing
    end
    for alg in (Ascher1(), Ascher2(), Ascher3(), Ascher4(), Ascher5(), Ascher6(), Ascher7()),
            guess in ([[1.0, 0.0]], VectorOfArray([[1.0, 0.0]])),
            adaptive in (false, true)
        @testset "$(typeof(alg)), $(typeof(guess)), adaptive = $adaptive" begin
            prob = BVProblem(f!, bc!, guess, (0.0, 1.0))
            sol = solve(prob, alg; dt = 0.1, adaptive)
            @test successful_retcode(sol)
            @test all(u ≈ [1.0, t] for (u, t) in zip(sol.u, sol.t))
        end
    end
end

# JET tests have been moved to the separate QA test group (test/qa/)

@testset "Two-point boundary allocation" begin
    f!(du, u, p, t) = (du[1] = u[2]; du[2] = 0; nothing)
    f(u, p, t) = [u[2], 0.0]
    for nleft in 0:2
        bca(u, p) = [u[1], u[2] - 1][1:nleft]
        bcb(u, p) = [u[1] - 1, u[2] - 1][(nleft + 1):2]
        bca!(res, u, p) = (res .= bca(u, p); nothing)
        bcb!(res, u, p) = (res .= bcb(u, p); nothing)
        prototype = (zeros(nleft), zeros(2 - nleft))
        for prob in (
                    TwoPointBVProblem(f!, (bca!, bcb!), zeros(2), (0.0, 1.0); bcresid_prototype = prototype),
                    TwoPointBVProblem(f, (bca, bcb), zeros(2), (0.0, 1.0)),
                ), adaptive in (false, true)
            sol = solve(prob, Ascher2(); dt = 0.25, adaptive, abstol = 1.0e-8)
            @test successful_retcode(sol)
            @test sol.u[1] ≈ [0, 1] atol = 1.0e-7
            @test sol.u[end] ≈ [1, 1] atol = 1.0e-7
        end
    end
end

@testset "Ascher two-point initial guesses" begin
    f(u, p, t) = [u[2], 0.0]
    bca(u, p) = [u[1] - 1.0]
    bcb(u, p) = [u[2] - 1.0]
    exact(t) = [1.0 + t, 1.0]
    for guess in ((p, t) -> exact(t), [exact(t) for t in 0.0:0.25:1.0])
        @testset "$(typeof(guess))" begin
            prob = TwoPointBVProblem(f, (bca, bcb), guess, (0.0, 1.0); nlls = false)
            sol = solve(prob, Ascher2(); dt = 0.25, adaptive = false)
            @test successful_retcode(sol)
            @test all(u ≈ exact(t) for (u, t) in zip(sol.u, sol.t))
        end
    end
end

@testset "Interpolated boundary conditions" begin
    # Two interior evaluation points in one residual also exercises coupling
    # between intervals, which separated side conditions cannot represent.
    f!(du, u, p, t) = (du[1] = u[2]; du[2] = 0; nothing)
    f(u, p, t) = [u[2], 0.0]
    function bc!(res, u, p, t)
        res[1] = u(pi / 4)[1] + pi / 2
        res[2] = u(pi / 2)[1] - pi / 2
        return nothing
    end
    bc(u, p, t) = [u(pi / 4)[1] + pi / 2, u(pi / 2)[1] - pi / 2]
    coupled(u, p, t) = [u(0.17)[1] + u(1.63)[1] - 3.6, u(0.31)[2] - 2]
    for alg in (Ascher1(), Ascher3(), Ascher5()), adaptive in (false, true)
        for prob in (
                BVProblem(f!, bc!, zeros(2), (0.0, 2.0)),
                BVProblem(f, bc, zeros(2), (0.0, 2.0)),
            )
            sol = solve(prob, alg; dt = 0.2, adaptive, abstol = 1.0e-8)
            @test successful_retcode(sol)
            @test sol(0.73) ≈ [4 * 0.73 - 3pi / 2, 4] atol = 1.0e-7
            @test maximum(abs, bc(sol, nothing, sol.t)) < 1.0e-7
        end
        sol = solve(
            BVProblem(f, coupled, zeros(2), (0.0, 2.0)), alg;
            dt = 0.2, adaptive, abstol = 1.0e-8
        )
        @test successful_retcode(sol)
        @test sol(0.73) ≈ [1.46, 2] atol = 1.0e-7

        # Exercise both interpolation call signatures, including vector times
        # returned as a DiffEqArray and in-place calls through the solution API.
        ts = [0.17, 0.73, 1.63]
        values = sol(ts)
        @test values.t == ts
        @test Array(values) ≈ [2 .* ts'; fill(2.0, 1, length(ts))] atol = 1.0e-7
        @test Array(sol(ts; idxs = 1)) ≈ 2 .* ts atol = 1.0e-7
        @test Array(sol(ts; idxs = [2, 1])) ≈ [fill(2.0, 1, length(ts)); 2 .* ts'] atol = 1.0e-7
        for continuity in (:left, :right)
            out = zeros(2)
            sol(out, 0.73; continuity)
            @test out ≈ [1.46, 2] atol = 1.0e-7
            selected = zeros(1)
            sol(selected, 0.73; idxs = [1], continuity)
            @test selected ≈ [1.46] atol = 1.0e-7
        end
    end
end

@testset "Ascher boundary interpolation for DAE components" begin
    using LinearAlgebra: Diagonal
    function f!(du, u, p, t)
        du[1] = u[2]
        du[2] = u[2] - t^2
        return nothing
    end
    function bc!(res, u, p, t)
        res[1] = u(0.37)[1] + u(0.71)[2] - (0.37^3 / 3 + 0.71^2 + 2)
        return nothing
    end
    fun = BVPFunction(
        f!, bc!; mass_matrix = Diagonal([1.0, 0.0]),
        bcresid_prototype = zeros(1)
    )
    prob = BVProblem(fun, zeros(2), (0.0, 1.0))
    for adaptive in (false, true)
        sol = solve(prob, Ascher3(); dt = 0.2, adaptive, abstol = 1.0e-8)
        @test successful_retcode(sol)
        @test sol(0.37) ≈ [2 + 0.37^3 / 3, 0.37^2] atol = 1.0e-7
        res = zeros(1)
        bc!(res, sol, nothing, sol.t)
        @test abs(res[1]) < 1.0e-7
    end
end

@testset "Adaptive interpolation after mesh redistribution" begin
    f!(du, u, p, t) = (du[1] = -p * u[1]; nothing)
    f(u, p, t) = -p .* u
    bc!(res, u, p, t) = (res[1] = u(0.037)[1] - exp(-p * 0.037); nothing)
    bc(u, p, t) = [u(0.037)[1] - exp(-p * 0.037)]
    for prob in (
            BVProblem(f!, bc!, [1.0], (0.0, 1.0), 20.0),
            BVProblem(f, bc, [1.0], (0.0, 1.0), 20.0),
        )
        sol = solve(prob, Ascher3(); dt = 0.1, adaptive = true, abstol = 1.0e-6)
        @test successful_retcode(sol)
        @test maximum(abs(sol(t)[1] - exp(-20t)) for t in range(0, 1; length = 21)) < 1.0e-6
        @test maximum(abs(u[1] - exp(-20t)) for (u, t) in zip(sol.u, sol.t)) < 1.0e-6
        @test abs(first(bc(sol, 20.0, sol.t))) < 1.0e-8
    end
end

@testset "Ascher algebraic stage guesses" begin
    bc!(res, u, p, t) = (res[1] = u(0.0)[1]; nothing)
    function singular!(du, u, p, t)
        iszero(u[2]) && error("The algebraic state is zero")
        du[1] = u[2]
        du[2] = 1 / u[2] - 1
        return nothing
    end
    function two_roots!(du, u, p, t)
        du[1] = u[2]
        du[2] = (u[2] + 1) * (u[2] - 2)
        return nothing
    end
    mass_matrix = [1.0 0.0; 0.0 0.0]
    singular = BVPFunction(singular!, bc!; mass_matrix)
    two_roots = BVPFunction(two_roots!, bc!; mass_matrix)
    for adaptive in (false, true)
        for guess in ([0.0, 0.8], (p, t) -> [t, 0.8], [[t, 0.8] for t in 0.0:0.5:1.0])
            @testset "Singular DAE, $(typeof(guess)), adaptive = $adaptive" begin
                prob = BVProblem(singular, guess, (0.0, 1.0))
                sol = solve(prob, Ascher4(); dt = 0.25, adaptive, abstol = 1.0e-8)
                @test successful_retcode(sol)
                @test all(sol(t) ≈ [t, 1.0] for t in (0.0, 0.37, 1.0))
            end
        end
        for (guess, root) in ((1.8, 2.0), (-0.8, -1.0))
            @testset "Root $root, adaptive = $adaptive" begin
                prob = BVProblem(two_roots, [0.0, guess], (0.0, 1.0))
                sol = solve(prob, Ascher4(); dt = 0.25, adaptive, abstol = 1.0e-8)
                @test successful_retcode(sol)
                @test all(sol(t) ≈ [root * t, root] for t in (0.0, 0.37, 1.0))
            end
        end
    end
end

@testset "Ascher differential stage guesses, adaptive = $adaptive" for adaptive in (false, true)
    function f!(du, u, p, t)
        u[1] > t || error("The differential state must exceed time")
        du[1] = 1
        return nothing
    end
    bc!(res, u, p, t) = (res[1] = u(0.0)[1] - 1; nothing)
    prob = BVProblem(f!, bc!, (p, t) -> [t + 0.01], (0.0, 1.0))
    sol = solve(prob, Ascher4(); dt = 0.25, adaptive, abstol = 1.0e-8)
    @test successful_retcode(sol)
    @test all(sol(t) ≈ [1 + t] for t in (0.0, 0.37, 1.0))
end

@testset "Ascher halved mesh transfer, origin = $origin" for origin in (0.0, 1.0e8)
    f!(du, u, p, t) = (du .= 0; nothing)
    bc!(res, u, p, t) = (res[1] = u(first(t))[1]; nothing)
    fun = BVPFunction(f!, bc!; mass_matrix = [1.0 0.0; 0.0 0.0])
    prob = BVProblem(fun, [0.0, 0.0], (origin, origin + 4))
    cache = init(prob, Ascher4(); dt = 1)
    for i in eachindex(cache.dmz)
        cache.z[i + 1][1] = cache.z[i][1] + i
        for stage in cache.dmz[i]
            stage .= i
        end
    end

    z, y, stages = BoundaryValueDiffEqAscher.__sample_on_halved_mesh(cache)
    BoundaryValueDiffEqAscher.halve_mesh!(cache)
    @test cache.mesh == origin .+ (0.0:0.5:4.0)
    @test only.(z) ≈ [0.0, 0.5, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0] atol = 1.0e-13 rtol = 0
    @test only.(y) ≈ [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0] atol = 1.0e-13 rtol = 0
    for (i, interval) in enumerate(stages), stage in interval
        @test stage ≈ fill(cld(i, 2), 2) atol = 1.0e-13 rtol = 0
    end
end

@testset "Ascher halved mesh transfer with a rounded midpoint" begin
    f!(du, u, p, t) = (du .= 0; nothing)
    bc!(res, u, p, t) = (res[1] = u(first(t))[1]; nothing)
    fun = BVPFunction(f!, bc!; mass_matrix = [1.0 0.0; 0.0 0.0])
    origin, width = 1.0e16, 6.0
    prob = BVProblem(fun, [0.0, 0.0], (origin, origin + width))
    cache = init(prob, Ascher4(); dt = width)
    stage_values(s) = [1 + 2s, 3 - s]
    cache.z[end][1] = 2width
    rho = cache.TU.rho
    for (stage, r) in zip(only(cache.dmz), rho)
        stage .= stage_values(r)
    end

    z, y, stages = BoundaryValueDiffEqAscher.__sample_on_halved_mesh(cache)
    BoundaryValueDiffEqAscher.halve_mesh!(cache)
    @test cache.mesh_dt == [4.0, 2.0]
    s_mid = (cache.mesh[2] - origin) / width
    @test only(z[2]) ≈ width * (s_mid + s_mid^2) atol = 1.0e-13 rtol = 0
    @test only(y[2]) ≈ 3 - s_mid atol = 1.0e-13 rtol = 0
    for (i, interval) in enumerate(stages), (stage, r) in zip(interval, rho)
        s = ((cache.mesh[i] - origin) + cache.mesh_dt[i] * r) / width
        @test stage ≈ stage_values(s) atol = 1.0e-13 rtol = 0
    end
end

@testset "Ascher sampled guess wrappers" begin
    using RecursiveArrayTools: DiffEqArray, VectorOfArray

    function f!(du, u, p, t)
        size(u) == size(du) == (1,) || error("Expected one state component")
        du[1] = 1
        return nothing
    end
    function bc!(res, u, p, t)
        ua = u(first(t))
        size(ua) == (1,) || error("Expected one boundary state component")
        res[1] = ua[1] - 1
        return nothing
    end
    times = [0.0, 0.12, 0.41, 0.84, 1.0]
    vector_guess = VectorOfArray([[0.8 + t] for t in 0.0:0.25:1.0])
    timed_guess = DiffEqArray([[0.8 + t] for t in times], times)
    for (guess, dt) in ((vector_guess, 0.25), (timed_guess, 0.1)), adaptive in (false, true)
        @testset "$(typeof(guess)), adaptive = $adaptive" begin
            prob = BVProblem(f!, bc!, guess, (0.0, 1.0))
            sol = solve(prob, Ascher4(); dt, adaptive, abstol = 1.0e-8)
            @test successful_retcode(sol)
            @test all(size(u) == (1,) && u ≈ [1 + t] for (u, t) in zip(sol.u, sol.t))
            @test sol(0.37) ≈ [1.37]
            if guess === timed_guess && !adaptive
                @test sol.t == times
            end
        end
    end

    @testset "Matrix states on a nonuniform mesh" begin
        initial = [1.0 2.0; 3.0 4.0]
        velocity = [1.0 -1.0; 2.0 -2.0]
        exact(t) = initial .+ t .* velocity
        function matrix_f!(du::AbstractMatrix, u::AbstractMatrix, p, t)
            du .= velocity
            return nothing
        end
        function matrix_bc!(res, u, p, t)
            ua = u(first(t))
            size(ua) == (2, 2) || error("Expected a 2×2 boundary state")
            res .= vec(ua .- initial)
            return nothing
        end
        matrix_times = [0.0, 0.13, 0.77, 1.0]
        guess = DiffEqArray([exact(t) .- 0.2 for t in matrix_times], matrix_times)
        prob = BVProblem(matrix_f!, matrix_bc!, guess, (0.0, 1.0))
        sol = solve(prob, Ascher4(); dt = 0.1, adaptive = false, abstol = 1.0e-8)
        @test successful_retcode(sol)
        @test sol.t == matrix_times
        for (i, t) in enumerate(sol.t)
            @test size(sol.u[i]) == (2, 2) && sol.u[i] ≈ exact(t)
            @test size(sol(t)) == (2, 2) && sol(t) ≈ exact(t)
        end
    end
end

@testset "Adaptive fine nonlinear solve failure" begin
    function f!(du, u, p, t)
        du[1] = 0
        du[2] = (u[2] - 1)^3 + (u[2] - 1) - (cospi(4t) + 1)
        return nothing
    end
    bc!(res, u, p, t) = (res[1] = u(0.0)[1]; nothing)
    fun = BVPFunction(f!, bc!; mass_matrix = [1.0 0.0; 0.0 0.0], bcresid_prototype = zeros(1))
    prob = BVProblem(fun, [0.0, 1.0], (0.0, 1.0))
    alg = Ascher1(; max_num_subintervals = 2)
    kwargs = (; dt = 0.5, abstol = 1.0e-12, nlsolve_kwargs = (; abstol = 1.0e-12, maxiters = 1))
    coarse = solve(prob, alg; kwargs..., adaptive = false)
    failed = solve(prob, alg; kwargs..., adaptive = true)
    @test successful_retcode(coarse)
    @test failed.retcode == ReturnCode.MaxIters
    @test failed.t == coarse.t
    @test all(failed(t) ≈ coarse(t) for t in 0.0:0.125:1.0)

    fine = solve(
        prob, alg; dt = 0.25, adaptive = false, abstol = 1.0e-12,
        nlsolve_kwargs = (; abstol = 1.0e-12, maxiters = 20)
    )
    @test successful_retcode(fine)
    @test maximum(
        abs((fine(t)[2] - 1)^3 + fine(t)[2] - 1 - (cospi(4t) + 1))
            for t in 0.125:0.25:0.875
    ) < 10eps(Float64)
end

@testset "Fine nonlinear solve failure on a reused cache" begin
    using LinearAlgebra: Diagonal
    f(u, p, t) = [t^2, (u[2] - 1)^3 + (u[2] - 1) - (1 - cospi(16t))]
    bc(u, p, t) = [u(0.0)[1] - 2]
    function analytic(u0, p, t)
        a = 1 - cospi(16t)
        sqrt3 = sqrt(3.0)
        y = 1 + (2 / sqrt3) * sinh(asinh(3 * sqrt3 * a / 2) / 3)
        return [2 + t^3 / 3, y]
    end
    @test abs(f(analytic(nothing, nothing, 1 / 16), nothing, 1 / 16)[2]) < 10eps(Float64)
    kwargs = (; mass_matrix = Diagonal([1.0, 0.0]), bcresid_prototype = zeros(1))
    # Midpoint collocation on the coarse mesh: the algebraic stage is exactly 1
    mesh = collect(0.0:0.25:1.0)
    nodes = cumsum([2.0; [0.25 * (t + 0.125)^2 for t in mesh[1:(end - 1)]]])
    function collocation(t)
        i = min(searchsortedlast(mesh, t), length(mesh) - 1)
        return [nodes[i] + (t - mesh[i]) * (mesh[i] + 0.125)^2, 1.0]
    end

    funs = (BVPFunction(f, bc; kwargs...), BVPFunction(f, bc; analytic, kwargs...))
    @testset "analytic = $(SciMLBase.has_analytic(fun))" for fun in funs
        prob = BVProblem(fun, [2.0, 1.0], (0.0, 1.0); nlls = Val(false))
        alg = Ascher1(; nlsolve = NewtonRaphson(), max_num_subintervals = 4)
        cache = init(
            prob, alg; dt = 0.5, abstol = 1.0,
            nlsolve_kwargs = (; abstol = 1.0e-12, maxiters = 1)
        )
        initial = solve!(cache)
        @test successful_retcode(initial)
        @test initial.t == [0.0, 0.5, 1.0]

        failed = solve!(cache)
        @test initial.t == [0.0, 0.5, 1.0]
        @test failed.retcode == ReturnCode.MaxIters
        @test failed.t == mesh
        @test length(failed.u) == length(failed.t)
        @test all(failed.u .≈ [[x, 1.0] for x in nodes])
        @test all(failed(t) ≈ collocation(t) for t in 0.0:0.0625:1.0)
    end
end

@testset "Adaptive recovery from fine nonlinear solve failure (cubic = $cubic)" for cubic in (1.0, 1000.0)
    using LinearAlgebra: Diagonal
    h(t) = 0.001 * (1 - (cospi(4t) * cospi(8t))^2)
    f(u, p, t) = [t^2, cubic * (u[2] - 1)^3 + (u[2] - 1) - h(t)]
    bc(u, p, t) = [u(0.0)[1] - 2]
    fun = BVPFunction(f, bc; mass_matrix = Diagonal([1.0, 0.0]), bcresid_prototype = zeros(1))
    prob = BVProblem(fun, [2.0, 1.0], (0.0, 1.0); nlls = Val(false))
    alg = Ascher1(; nlsolve = NewtonRaphson(), max_num_subintervals = 16)
    sol = solve(
        prob, alg; dt = 0.5, abstol = 0.004,
        nlsolve_kwargs = (; abstol = 1.0e-12, maxiters = 1)
    )

    @test successful_retcode(sol)
    @test length(sol.t) > 3
    @test maximum(abs(sol(t)[1] - (2 + t^3 / 3)) for t in 0.0:(1 / 128):1.0) < 0.004
    @test maximum(abs(f(sol(t), nothing, t)[2]) for t in 0.0625:0.125:0.9375) < 1.0e-12
end

@testset "Ascher guess with unequal repeated samples" begin
    times = [0.0, 0.5, 0.5, 1.0]
    samples = [[0.0], [1.0], [3.0], [5.0]]
    @test BoundaryValueDiffEqAscher.__ascher_linear_interp_state(samples, times, 0.25) == [0.5]
    @test BoundaryValueDiffEqAscher.__ascher_linear_interp_state(samples, times, 0.5) == [3.0]
    @test BoundaryValueDiffEqAscher.__ascher_linear_interp_state(samples, times, 0.75) == [4.0]
end
