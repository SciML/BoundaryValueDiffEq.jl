using BoundaryValueDiffEqMIRK
import ADTypes
using ADTypes: AutoFiniteDiff, AutoSparse
using BoundaryValueDiffEqCore: BVPJacobianAlgorithm, DefectControl, GlobalErrorControl,
    __split_kwargs,
    HybridErrorControl, SequentialErrorControl
using RecursiveArrayTools: DiffEqArray, VectorOfArray
import SciMLBase
using SciMLBase: BVPFunction, BVProblem, ODEFunction, TwoPointBVProblem, init, remake, solve
using SparseArrays: sparse
using Test

struct JacobianOnlySparsityDetector <: ADTypes.AbstractSparsityDetector end
function ADTypes.jacobian_sparsity(f!, y, x, ::JacobianOnlySparsityDetector)
    return sparse(trues(length(y), length(x)))
end
function ADTypes.jacobian_sparsity(f, x, ::JacobianOnlySparsityDetector)
    return sparse(trues(length(f(x)), length(x)))
end

struct HessianCapableSparsityDetector <: ADTypes.AbstractSparsityDetector end
function ADTypes.hessian_sparsity(f, x, ::HessianCapableSparsityDetector)
    return sparse(trues(length(x), length(x)))
end

@testset "Finite-difference Hessian fallback warning" begin
    using ADTypes: KnownHessianSparsityDetector
    using OptimizationIpopt
    using SparseArrays: sparse

    function zero_dynamics!(du, u, p, t)
        return fill!(du, 0)
    end
    function fixed_boundary!(resid, u, p, t)
        resid .= u(0.0) .- (1.5, 2.5)
        return nothing
    end
    function cubic_cost(u, p)
        x, y = u(0.0)
        return x^3 + x * y + 3 * y^2
    end
    prob = BVProblem(
        BVPFunction(zero_dynamics!, fixed_boundary!; cost = cubic_cost),
        [1.5, 2.5], (0.0, 1.0)
    )
    fd = AutoFiniteDiff()
    # Use a dense Hessian pattern for the two states at three mesh points.
    hessian_sparsity = KnownHessianSparsityDetector(sparse(trues(6, 6)))
    jac_alg = BVPJacobianAlgorithm(
        AutoSparse(fd; sparsity_detector = hessian_sparsity);
        bc_diffmode = fd, nonbc_diffmode = fd
    )
    alg = MIRK4(; jac_alg, optimize = IpoptOptimizer(; hessian_approximation = "exact"))

    sol = @test_logs (:warn, r"missing_second_order_ad") match_mode = :any solve(
        prob, alg; dt = 0.5, adaptive = false
    )
    @test SciMLBase.successful_retcode(sol)
    @test all(u -> u ≈ [1.5, 2.5], sol.u)
end

@testset "Explicit second-order AD in a MIRK optimization solve" begin
    using ADTypes: AutoForwardDiff, KnownHessianSparsityDetector
    using DifferentiationInterface: SecondOrder
    using Logging: Warn
    using OptimizationIpopt
    using SparseArrays: sparse

    function zero_dynamics!(du, u, p, t)
        return fill!(du, 0)
    end
    function boundary!(resid, u, p, t)
        return resid[1] = u(0.0)[1]^2 - 2.25
    end
    function cubic_cost(u, p)
        x, y = u(0.0)
        return x^3 + x * y + 3 * y^2 - 16.5 * y
    end
    prob = BVProblem(
        BVPFunction(zero_dynamics!, boundary!; cost = cubic_cost, bcresid_prototype = zeros(1)),
        [1.25, 2.0], (0.0, 1.0)
    )
    pair = SecondOrder(AutoForwardDiff(; chunksize = 1), AutoForwardDiff())
    hessian_pattern = sparse(trues(6, 6))
    sparse_pair = AutoSparse(
        pair; sparsity_detector = KnownHessianSparsityDetector(hessian_pattern)
    )
    configurations = (
        (
            "Separate boundary backend",
            BVPJacobianAlgorithm(; bc_diffmode = AutoFiniteDiff(), nonbc_diffmode = pair),
            nothing,
        ),
        ("Shared Hessian-only detector", BVPJacobianAlgorithm(sparse_pair), hessian_pattern),
    )

    @testset "$name" for (name, jac_alg, pattern) in configurations
        alg = MIRK4(; jac_alg, optimize = IpoptOptimizer(; hessian_approximation = "exact"))
        sol = @test_logs min_level = Warn solve(prob, alg; dt = 0.5, adaptive = false)
        @test SciMLBase.successful_retcode(sol)
        @test all(u -> u ≈ [1.5, 2.5], sol.u)

        opt_cache = sol.original.cache
        if pattern !== nothing
            @test opt_cache.f.lag_hess_prototype == pattern
        end
        hess = float.(opt_cache.f.lag_hess_prototype)
        multipliers = zeros(length(opt_cache.ucons))
        multipliers[1] = 3
        # The objective and the weighted boundary constraint both act on the first mesh point.
        opt_cache.f.lag_h(hess, repeat([1.5, 2.5], length(sol.u)), 2.0, multipliers)
        expected = zeros(size(hess))
        expected[1:2, 1:2] .= [24.0 2.0; 2.0 12.0]
        @test hess ≈ expected
    end
end

@testset "MIRK optimization derivative structure" begin
    using ADTypes: AutoForwardDiff, KnownHessianSparsityDetector
    using DifferentiationInterface: SecondOrder
    using OptimizationIpopt
    using SparseArrays: nnz, nzrange, rowvals, sparse

    zero_dynamics!(du, u, p, t) = fill!(du, 0)
    pair = SecondOrder(AutoForwardDiff(; chunksize = 1), AutoForwardDiff())
    sparse_pair = AutoSparse(
        pair; sparsity_detector = KnownHessianSparsityDetector(sparse(trues(6, 6)))
    )
    optimize = IpoptOptimizer(; hessian_approximation = "exact")

    @testset "Hessian detector on the collocation backend" begin
        function boundary!(resid, u, p, t)
            resid .= u(0.0) .- (1.5, 2.5)
            return nothing
        end
        function cost(u, p)
            x, y = u(0.0)
            return x^2 + max(y - 1, 0)^4
        end
        prob = BVProblem(
            BVPFunction(zero_dynamics!, boundary!; cost, bcresid_prototype = zeros(2)),
            [1.5, 0.5], (0.0, 1.0); lb = [-Inf, -Inf], ub = [Inf, 3.0]
        )
        jac_alg = BVPJacobianAlgorithm(; bc_diffmode = AutoForwardDiff(), nonbc_diffmode = sparse_pair)
        sol = solve(prob, MIRK4(; jac_alg, optimize); dt = 0.5, adaptive = false)
        @test SciMLBase.successful_retcode(sol)
        @test all(u -> u ≈ [1.5, 2.5], sol.u)

        opt_sol = sol.original
        opt_cache = opt_sol.cache
        hess = float.(opt_cache.f.lag_hess_prototype)
        opt_cache.f.lag_h(hess, opt_sol.u, 1.0, zeros(length(opt_cache.ucons)))
        @test hess[2, 2] ≈ 27.0
    end

    @testset "Boundary Jacobian with an initially zero derivative" begin
        function boundary!(resid, u, p, t)
            x, y = u(0.0)
            return resid[1] = x + y^2 - 7.75
        end
        cost(u, p) = (u(0.0)[2] - 2.5)^2
        prob = BVProblem(
            BVPFunction(zero_dynamics!, boundary!; cost, bcresid_prototype = zeros(1)),
            [7.75, 0.0], (0.0, 1.0)
        )
        jac_alg = BVPJacobianAlgorithm(sparse_pair)
        sol = solve(prob, MIRK4(; jac_alg, optimize); dt = 0.5, adaptive = false)
        @test SciMLBase.successful_retcode(sol)
        @test all(u -> u ≈ [1.5, 2.5], sol.u)
        prototype = sol.original.cache.f.cons_jac_prototype
        @test 1 in rowvals(prototype)[nzrange(prototype, 2)]
    end

    @testset "Jacobian-only detector uses default Hessian sparsity" begin
        function boundary!(resid, u, p, t)
            resid .= u(0.0) .- (1.5, 2.5)
            return nothing
        end
        function cost(u, p)
            x, y = u(0.0)
            return x^3 + x * y + 3 * y^2
        end
        prob = BVProblem(
            BVPFunction(zero_dynamics!, boundary!; cost, bcresid_prototype = zeros(2)),
            [1.5, 2.5], (0.0, 1.0)
        )
        jac_mode = AutoSparse(
            AutoForwardDiff(); sparsity_detector = JacobianOnlySparsityDetector()
        )
        hessian_mode = AutoSparse(
            AutoForwardDiff(); sparsity_detector = HessianCapableSparsityDetector()
        )
        @test BoundaryValueDiffEqMIRK.__mirk_hessian_sparsity_mode(jac_mode) === nothing
        @test BoundaryValueDiffEqMIRK.__mirk_hessian_sparsity_mode(hessian_mode) === hessian_mode
        jac_alg = BVPJacobianAlgorithm(jac_mode)
        sol = solve(prob, MIRK4(; jac_alg, optimize); dt = 0.5, adaptive = false)
        @test SciMLBase.successful_retcode(sol)
        @test all(u -> u ≈ [1.5, 2.5], sol.u)
    end

    @testset "Endpoint boundary Jacobian remains structurally sparse" begin
        function boundary!(resid, u, p, t)
            resid .= u(0.0) .- (1.5, 2.5)
            return nothing
        end
        function cost(u, p)
            x, y = u(0.0)
            return (x - 1.5)^2 + (y - 2.5)^2
        end
        prob = BVProblem(
            BVPFunction(zero_dynamics!, boundary!; cost, bcresid_prototype = zeros(2)),
            [1.5, 2.5], (0.0, 1.0)
        )
        sol = solve(prob, MIRK4(; optimize); dt = 0.5, adaptive = false)
        @test SciMLBase.successful_retcode(sol)
        prototype = sol.original.cache.f.cons_jac_prototype
        @test nnz(prototype[1:2, 1:2]) == 2
        @test nnz(prototype[1:2, 3:end]) == 0
    end
end

for order in (2, 3, 4, 5, 6)
    s = Symbol("MIRK$(order)")
    @eval mirk_solver(::Val{$order}, args...; kwargs...) = $(s)(args...; kwargs...)
end

# First order test
function f1!(du, u, p, t)
    du[1] = u[2]
    return du[2] = 0
end
f1(u, p, t) = [u[2], 0]

# Second order linear test
function f2!(du, u, p, t)
    du[1] = u[2]
    return du[2] = -u[1]
end
f2(u, p, t) = [u[2], -u[1]]

function boundary!(residual, u, p, t)
    residual[1] = u(0.0)[1] - 5
    return residual[2] = u(5.0)[1]
end
boundary(u, p, t) = [u(0.0)[1] - 5, u(5.0)[1]]

# Array indexing for boundary conditions
function boundary_indexing!(residual, u, p, t)
    residual[1] = u[:, 1][1] - 5
    return residual[2] = u[:, end][1]
end
boundary_indexing(u, p, t) = [u[:, 1][1] - 5, u[:, end][1]]

function boundary_two_point_a!(resida, ua, p)
    return resida[1] = ua[1] - 5
end
function boundary_two_point_b!(residb, ub, p)
    return residb[1] = ub[1]
end

boundary_two_point_a(ua, p) = [ua[1] - 5]
boundary_two_point_b(ub, p) = [ub[1]]

# Not able to change the initial condition.
# Hard coded solution.
odef1! = ODEFunction(f1!, analytic = (u0, p, t) -> [5 - t, -1])
odef1 = ODEFunction(f1, analytic = (u0, p, t) -> [5 - t, -1])

odef2! = ODEFunction(
    f2!, analytic = (
        u0, p, t,
    ) -> [5 * (cos(t) - cot(5) * sin(t)), 5 * (-cos(t) * cot(5) - sin(t))]
)
odef2 = ODEFunction(
    f2, analytic = (
        u0, p, t,
    ) -> [5 * (cos(t) - cot(5) * sin(t)), 5 * (-cos(t) * cot(5) - sin(t))]
)

bcresid_prototype = (Array{Float64}(undef, 1), Array{Float64}(undef, 1))

tspan = (0.0, 5.0)
u0 = [5.0, -3.5]

probArr = [
    BVProblem(odef1!, boundary!, u0, tspan, nlls = Val(false)),
    BVProblem(odef1, boundary, u0, tspan, nlls = Val(false)),
    BVProblem(odef2!, boundary!, u0, tspan, nlls = Val(false)),
    BVProblem(odef2, boundary, u0, tspan, nlls = Val(false)),
    BVProblem(odef2!, boundary_indexing!, u0, tspan, nlls = Val(false)),
    BVProblem(odef2, boundary_indexing, u0, tspan, nlls = Val(false)),
    TwoPointBVProblem(
        odef1!, (boundary_two_point_a!, boundary_two_point_b!),
        u0, tspan; bcresid_prototype, nlls = Val(false)
    ),
    TwoPointBVProblem(
        odef1, (boundary_two_point_a, boundary_two_point_b),
        u0, tspan; bcresid_prototype, nlls = Val(false)
    ),
    TwoPointBVProblem(
        odef2!, (boundary_two_point_a!, boundary_two_point_b!),
        u0, tspan; bcresid_prototype, nlls = Val(false)
    ),
    TwoPointBVProblem(
        odef2, (boundary_two_point_a, boundary_two_point_b),
        u0, tspan; bcresid_prototype, nlls = Val(false)
    ),
]

testTol = 0.4
affineTol = 1.0e-2
dts = 1 .// 2 .^ (3:-1:1)


@testset "Affineness" begin
    using LinearAlgebra

    @testset "Problem: $i" for i in (1, 2, 7, 8)
        prob = probArr[i]
        @testset "MIRK$order" for order in (2, 3, 4, 5, 6)
            sol = solve(prob, mirk_solver(Val(order)); dt = 0.2)
            @test norm(diff(first.(sol.u)) .+ 0.2, Inf) + abs(sol.u[1][1] - 5) < affineTol
        end

        @testset "MIRK$(order)I" for order in (6,)
            sol = solve(prob, MIRK6I(); dt = 0.2)
            @test norm(diff(first.(sol.u)) .+ 0.2, Inf) + abs(sol.u[1][1] - 5) < affineTol
        end
    end
end

# JET tests have been moved to the separate QA test group (test/qa/)

@testset "Convergence on Linear" begin
    using LinearAlgebra, DiffEqDevTools

    @testset "Problem: $i" for i in (3, 4, 5, 6, 9, 10)
        prob = probArr[i]
        @testset "MIRK$order" for (_, order) in enumerate((2, 3, 4, 5, 6))
            sim = test_convergence(
                dts, prob, mirk_solver(Val(order)); abstol = 1.0e-8, reltol = 1.0e-8
            )
            @test sim.𝒪est[:final] ≈ order atol = testTol
        end

        @testset "MIRK$(order)I" for (_, order) in enumerate((6,))
            sim = test_convergence(dts, prob, MIRK6I(); abstol = 1.0e-8, reltol = 1.0e-8)
            @test sim.𝒪est[:final] ≈ order atol = testTol
        end
    end
end

# FIXME: This is a really bad test. Needs interpolation
@testset "Simple Pendulum" begin
    using StaticArrays

    tspan = (0.0, π / 2)
    function simplependulum!(du, u, p, t)
        g, L, θ, dθ = 9.81, 1.0, u[1], u[2]
        du[1] = dθ
        du[2] = -(g / L) * sin(θ)
    end

    function bc_pendulum!(residual, u, p, t)
        residual[1] = u(pi / 4)[1] + π / 2 # the solution at the middle of the time span should be -pi/2
        residual[2] = u(pi / 2)[1] - π / 2 # the solution at the end of the time span should be pi/2
    end

    u0 = MVector{2}([pi / 2, pi / 2])
    bvp1 = BVProblem(simplependulum!, bc_pendulum!, u0, tspan)

    jac_alg = BVPJacobianAlgorithm(;
        bc_diffmode = AutoFiniteDiff(), nonbc_diffmode = AutoSparse(AutoFiniteDiff())
    )

    # Using ForwardDiff might lead to Cache expansion warnings
    @test_nowarn solve(bvp1, MIRK2(; jac_alg); dt = 0.005)
    @test_nowarn solve(bvp1, MIRK3(; jac_alg); dt = 0.005)
    @test_nowarn solve(bvp1, MIRK4(; jac_alg); dt = 0.05)
    @test_nowarn solve(bvp1, MIRK5(; jac_alg); dt = 0.05)
    @test_nowarn solve(bvp1, MIRK6(; jac_alg); dt = 0.05)
    @test_nowarn solve(bvp1, MIRK6I(; jac_alg); dt = 0.05)
end

@testset "Interpolation" begin
    using LinearAlgebra
    testTol = 1.0e-6

    for order in (2, 3, 4, 5, 6)
        s = Symbol("MIRK$(order)")
        @eval mirk_solver(::Val{$order}) = $(s)()
    end
    @testset "Test interpolation on two-point BVP" begin
        λ = 1
        function prob_tp_analytic(u, λ, t)
            a = 1 / sqrt(λ)
            return [
                (exp(-a * t) - exp((t - 2) * a)) / (1 - exp(-2 * a)),
                (-a * exp(-t * a) - a * exp((t - 2) * a)) / (1 - exp(-2 * a)),
            ]
        end

        function prob_tp_analytic_derivative(u, λ, t)
            a = 1 / sqrt(λ)
            return [
                (-a * exp(-t * a) - a * exp((t - 2) * a)) / (1 - exp(-2 * a)),
                (exp(-a * t) - exp((t - 2) * a)) / (1 - exp(-2 * a)),
            ]
        end

        function prob_tp_f!(du, u, p, t)
            du[1] = u[2]
            du[2] = 1 / p * u[1]
        end
        function prob_tp_bc!(res, u, p, t)
            res[1] = u(0.0)[1] - 1
            res[2] = u(1.0)[1]
        end

        prob_tp_function = ODEFunction(prob_tp_f!, analytic = prob_tp_analytic)
        prob_tp_tspan = (0.0, 1.0)
        prob_tp = BVProblem(
            prob_tp_function, prob_tp_bc!, [1.0, 0.0], prob_tp_tspan, λ
        )

        @testset "Interpolation for adaptive MIRK$order" for order in (2, 3, 4, 5, 6)
            sol = solve(prob_tp, mirk_solver(Val(order)); dt = 0.001)
            sol_analytic = prob_tp_analytic(nothing, λ, 0.001)

            @test sol(0.001) ≈ sol_analytic atol = testTol
            @test sol(0.001; idxs = [1, 2]) ≈ sol_analytic atol = testTol
            @test sol(0.001; idxs = 1) ≈ sol_analytic[1] atol = testTol
            @test sol(0.001; idxs = 2) ≈ sol_analytic[2] atol = testTol
        end

        @testset "Interpolation for non-adaptive MIRK$order" for order in (2, 3, 4, 5, 6)
            sol = solve(prob_tp, mirk_solver(Val(order)); dt = 0.001, adaptive = false)

            @test_nowarn sol(0.01)
            @test_nowarn sol(0.01; idxs = [1, 2])
            @test_nowarn sol(0.01; idxs = 1)
            @test_nowarn sol(0.01; idxs = 2)
        end

        @testset "Interpolation for solution derivative" for order in (2, 3, 4, 5, 6)
            sol = solve(prob_tp, mirk_solver(Val(order)); dt = 0.001)
            sol_analytic = prob_tp_analytic(nothing, λ, 0.04)
            dsol_analytic = prob_tp_analytic_derivative(nothing, λ, 0.04)

            @test sol(0.04, Val{0}) ≈ sol_analytic atol = testTol
            @test sol(0.04, Val{1}) ≈ dsol_analytic atol = testTol
        end

        @testset "Interpolation for adaptive MIRK$(order)I" for order in (6,)
            sol = solve(prob_tp, MIRK6I(); dt = 0.001)
            sol_analytic = prob_tp_analytic(nothing, λ, 0.001)

            @test sol(0.001) ≈ sol_analytic atol = testTol
            @test sol(0.001; idxs = [1, 2]) ≈ sol_analytic atol = testTol
            @test sol(0.001; idxs = 1) ≈ sol_analytic[1] atol = testTol
            @test sol(0.001; idxs = 2) ≈ sol_analytic[2] atol = testTol
        end

        @testset "Interpolation for non-adaptive MIRK$(order)I" for order in (6,)
            sol = solve(prob_tp, MIRK6I(); dt = 0.001, adaptive = false)

            @test_nowarn sol(0.01)
            @test_nowarn sol(0.01; idxs = [1, 2])
            @test_nowarn sol(0.01; idxs = 1)
            @test_nowarn sol(0.01; idxs = 2)
        end

        @testset "Interpolation for solution derivative" for order in (6,)
            sol = solve(prob_tp, MIRK6I(); dt = 0.001)
            sol_analytic = prob_tp_analytic(nothing, λ, 0.04)
            dsol_analytic = prob_tp_analytic_derivative(nothing, λ, 0.04)

            @test sol(0.04, Val{0}) ≈ sol_analytic atol = testTol
            @test sol(0.04, Val{1}) ≈ dsol_analytic atol = testTol
        end
    end

    @testset "Test interpolation on multi-point BVP" begin
        function prob_mp_analytic(u, p, t)
            return [
                sin(t),
                cos(t),
            ]
        end

        # ODE system
        function prob_mp_f!(du, u, p, t)
            du[1] = u[2]
            du[2] = -u[1]
        end

        # Independent multi-point boundary conditions
        function prob_mp_bc!(residual, sol, p, t)
            residual[1] = sol(pi / 6)[1] - 0.5
            residual[2] = sol(pi / 3)[2] - 0.5
        end

        prob_mp_function = ODEFunction(prob_mp_f!, analytic = prob_mp_analytic)
        prob_mp_tspan = (0.0, pi / 2)
        prob_mp = BVProblem(prob_mp_function, prob_mp_bc!, [0.0, 1.0], prob_mp_tspan)

        @testset "Interpolation for adaptive MIRK$order" for order in (2, 3, 4, 5, 6)
            sol = solve(prob_mp, mirk_solver(Val(order)); dt = 0.001)
            sol_analytic_1 = prob_mp_analytic(nothing, nothing, pi / 6)
            sol_analytic_2 = prob_mp_analytic(nothing, nothing, pi / 3)

            @test sol(pi / 6) ≈ sol_analytic_1 atol = testTol
            @test sol(pi / 3) ≈ sol_analytic_2 atol = testTol
        end

        @testset "Interpolation for non-adaptive MIRK$order" for order in (2, 3, 4, 5, 6)
            sol = solve(prob_mp, mirk_solver(Val(order)); dt = 0.001, adaptive = false)
            sol_analytic_1 = prob_mp_analytic(nothing, nothing, pi / 6)
            sol_analytic_2 = prob_mp_analytic(nothing, nothing, pi / 3)

            @test sol(pi / 6) ≈ sol_analytic_1 atol = testTol
            @test sol(pi / 3) ≈ sol_analytic_2 atol = testTol
        end
    end
end

@testset "Swirling Flow III" begin
    # Reported in https://github.com/SciML/BoundaryValueDiffEq.jl/issues/153
    eps = 0.01
    function swirling_flow!(du, u, p, t)
        eps = p
        du[1] = u[2]
        du[2] = (u[1] * u[4] - u[3] * u[2]) / eps
        du[3] = u[4]
        du[4] = u[5]
        du[5] = u[6]
        du[6] = (-u[3] * u[6] - u[1] * u[2]) / eps
        return
    end

    function swirling_flow_bc!(res, u, p, t)
        res[1] = u(0.0)[1] + 1.0
        res[2] = u(0.0)[3]
        res[3] = u(0.0)[4]
        res[4] = u(1.0)[1] - 1.0
        res[5] = u(1.0)[3]
        res[6] = u(1.0)[4]
        return
    end

    tspan = (0.0, 1.0)
    u0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    prob = BVProblem(swirling_flow!, swirling_flow_bc!, u0, tspan, eps)

    @test_nowarn solve(prob, MIRK4(); dt = 0.01, abstol = 1.0e-4)
end

@testset "Solve using Continuation" begin
    using RecursiveArrayTools

    g = 9.81
    L = 1.0
    tspan = (0.0, pi / 2)
    function simplependulum!(du, u, p, t)
        θ = u[1]
        dθ = u[2]
        du[1] = dθ
        du[2] = -(g / L) * sin(θ)
    end

    function bc2a!(resid_a, u_a, p) # u_a is at the beginning of the time span
        x0 = p
        resid_a[1] = u_a[1] - x0 # the solution at the beginning of the time span should be -pi/2
    end
    function bc2b!(resid_b, u_b, p) # u_b is at the ending of the time span
        x0 = p
        resid_b[1] = u_b[1] - pi / 2 # the solution at the end of the time span should be pi/2
    end

    bvp3 = TwoPointBVProblem(
        simplependulum!, (bc2a!, bc2b!), [pi / 2, pi / 2], (pi / 4, pi / 2),
        -pi / 2; bcresid_prototype = (zeros(1), zeros(1))
    )
    sol3 = solve(bvp3, MIRK4(), dt = 0.05)

    bvp4 = TwoPointBVProblem(
        simplependulum!, (bc2a!, bc2b!), sol3, (0, pi / 2),
        pi / 2; bcresid_prototype = (zeros(1), zeros(1))
    )
    @test SciMLBase.successful_retcode(solve(bvp4, MIRK4(), dt = 0.05))

    bvp5 = TwoPointBVProblem(
        simplependulum!, (bc2a!, bc2b!), DiffEqArray(sol3.u, sol3.t),
        (0, pi / 2), pi / 2; bcresid_prototype = (zeros(1), zeros(1))
    )
    @test SciMLBase.successful_retcode(solve(bvp5, MIRK4(), dt = 0.05))
end

@testset "Compatibility with StaticArrays" begin
    using StaticArrays
    g = 9.81
    L = 1.0
    tspan = (0.0, pi / 2)
    function simplependulum!(du, u, p, t)
        θ = u[1]
        dθ = u[2]
        du[1] = dθ
        du[2] = -(g / L) * sin(θ)
    end

    function bc2a!(resid_a, u_a, p) # u_a is at the beginning of the time span
        resid_a[1] = u_a[1] + pi / 2 # the solution at the beginning of the time span should be -pi/2
    end
    function bc2b!(resid_b, u_b, p) # u_b is at the ending of the time span
        resid_b[1] = u_b[1] - pi / 2 # the solution at the end of the time span should be pi/2
    end

    bvp_SA = TwoPointBVProblem(
        simplependulum!, (bc2a!, bc2b!), MVector{2}([pi / 2, pi / 2]),
        tspan; bcresid_prototype = (zeros(1), zeros(1))
    )
    sol_SA = solve(bvp_SA, MIRK4(), dt = 0.05)
    @test SciMLBase.successful_retcode(sol_SA.retcode)
end

@testset "Error Control Adaptivity" begin
    tspan = (0.0, pi / 2)
    function simplependulum!(du, u, p, t)
        θ = u[1]
        dθ = u[2]
        du[1] = dθ
        du[2] = -9.81 * sin(θ)
    end
    function bc!(residual, u, p, t)
        residual[1] = u(pi / 4)[1] + pi / 2
        residual[2] = u(pi / 2)[1] - pi / 2
    end
    prob = BVProblem(simplependulum!, bc!, [pi / 2, pi / 2], tspan)
    for error_control in (
            DefectControl(), GlobalErrorControl(),
            SequentialErrorControl(), HybridErrorControl(),
        )
        @test_nowarn sol = solve(
            prob, MIRK4(), dt = 0.05, abstol = 1.0e-5, controller = error_control
        )
    end
end

# https://github.com/SciML/BoundaryValueDiffEq.jl/issues/319
@testset "Test interpolant evaluation with big defect" begin
    function lotka!(du, u, p, t)
        x = u[1]
        y = u[2]
        du[1] = p[1] * x - p[2] * x * y
        du[2] = -p[3] * y + p[4] * x * y
    end

    function bc!(resid, u, p, t)
        resid[1] = u(0.0)[1] - 1.0
        resid[2] = u(0.0)[2] - 2.0
    end
    bvp = BVProblem(lotka!, bc!, [1.0, 2.0], (0, 10), [7.5, 4.0, 8, 5])
    for order in (4, 5, 6)
        sol = solve(bvp, mirk_solver(Val(order)), dt = 0.01)
        @test SciMLBase.successful_retcode(sol)
    end
end

@testset "Test maxsol and minsol" begin
    function prob_mp_analytic(u, p, t)
        return [
            sin(t),
            cos(t),
        ]
    end

    function prob_mp_f!(du, u, p, t)
        du[1] = u[2]
        du[2] = -u[1]
    end

    function prob_mp_bc!(residual, sol, p, t)
        residual[1] = maxsol(sol, (0.0, pi / 2)) - 1.0
        residual[2] = minsol(sol, (0.0, pi / 2)) - 0.0
    end

    prob_mp_function = ODEFunction(prob_mp_f!, analytic = prob_mp_analytic)
    prob_mp_tspan = (0.0, pi / 2)
    # A constant guess has an identically zero interpolant derivative, making the
    # critical-point solves inside maxsol/minsol degenerate. Use a perturbed
    # sinusoid so this tests extrema-based boundary conditions from a nonflat guess.
    prob_mp_guess(p, t) = 0.9 .* prob_mp_analytic(nothing, p, t)
    prob = BVProblem(prob_mp_function, prob_mp_bc!, prob_mp_guess, prob_mp_tspan)

    for order in (4, 6)
        sol = solve(prob, mirk_solver(Val(order)), dt = 0.05)
        @test SciMLBase.successful_retcode(sol)
        @test maximum(abs, sol.resid) < 1.0e-6
        for t in range(prob_mp_tspan...; length = 21)
            @test sol(t) ≈ prob_mp_analytic(nothing, nothing, t) atol = 1.0e-5
        end
    end
end

@testset "Test unknown parameters estimation" begin
    tspan = (0.0, pi)
    function f!(du, u, p, t)
        du[1] = u[2]
        du[2] = -(p[1] - 10 * cos(2 * t)) * u[1]
    end
    function bca!(res, u, p)
        res[1] = u[2]
        res[2] = u[1] - 1.0
    end
    function bcb!(res, u, p)
        res[1] = u[2]
    end
    function guess(p, t)
        return [cos(4t); -4sin(4t)]
    end
    bvp = TwoPointBVProblem(
        f!, (bca!, bcb!), guess, tspan, [15.0],
        bcresid_prototype = (zeros(2), zeros(1)), tune_parameters = true
    )
    sol = solve(bvp, MIRK4(), dt = 0.05)

    @test sol.prob.p ≈ [17.09658] atol = 1.0e-4

    tspan = (0.0, pi)
    function f!(du, u, p, t)
        du[1] = u[2]
        du[2] = -(p[1] - 10 * cos(2 * t)) * u[1]
    end
    function bc!(res, u, p, t)
        res[1] = u(0.0)[2]
        res[2] = u(0.0)[1] - 1.0
        res[3] = u(pi)[2]
    end
    function guess(p, t)
        return [cos(4t); -4sin(4t)]
    end
    bvp = TwoPointBVProblem(
        f!, (bca!, bcb!), guess, tspan, [15.0],
        bcresid_prototype = (zeros(2), zeros(1)), tune_parameters = true
    )
    sol = solve(bvp, MIRK4(), dt = 0.05)

    @test sol.prob.p ≈ [17.09658] atol = 1.0e-4
end

@testset "Test unknown parameters estimation with SciMLStructures" begin
    using BoundaryValueDiffEqMIRK, SciMLStructures, OptimizationIpopt

    # Define a custom struct that wraps parameters
    struct MyParams{T}
        params::T
    end

    # Implement SciMLStructures interface
    SciMLStructures.isscimlstructure(::MyParams) = true
    SciMLStructures.ismutablescimlstructure(::MyParams) = false
    function SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::MyParams)
        repack = let p = p
            (newp) -> MyParams(newp)
        end
        return p.params, repack, false
    end

    # Problem setup (same as vector test)
    tspan = (0.0, pi)
    function f!(du, u, p, t)
        params = p isa MyParams ? p.params : p
        du[1] = u[2]
        du[2] = -(params[1] - 10 * cos(2 * t)) * u[1]
    end
    function bca!(res, u, p)
        res[1] = u[2]
        res[2] = u[1] - 1.0
    end
    function bcb!(res, u, p)
        res[1] = u[2]
    end
    function guess(p, t)
        return [cos(4t); -4sin(4t)]
    end

    # Test with nlsolve (default)
    @testset "nlsolve" begin
        bvp_vec = TwoPointBVProblem(
            f!, (bca!, bcb!), guess, tspan, [15.0],
            bcresid_prototype = (zeros(2), zeros(1)), tune_parameters = true
        )
        sol_vec = solve(bvp_vec, MIRK4(), dt = 0.05)

        bvp_struct = TwoPointBVProblem(
            f!, (bca!, bcb!), guess, tspan, MyParams([15.0]),
            bcresid_prototype = (zeros(2), zeros(1)), tune_parameters = true
        )
        sol_struct = solve(bvp_struct, MIRK4(), dt = 0.05)

        @test sol_vec.prob.p ≈ [17.09658] atol = 1.0e-4
        @test sol_struct.prob.p isa MyParams
        @test sol_struct.prob.p.params ≈ [17.09658] atol = 1.0e-4
        @test sol_struct.prob.p.params ≈ sol_vec.prob.p atol = 1.0e-10
    end

    # Test with optimize
    @testset "optimize" begin
        bvp_vec = TwoPointBVProblem(
            f!, (bca!, bcb!), guess, tspan, [15.0],
            bcresid_prototype = (zeros(2), zeros(1)), tune_parameters = true
        )
        sol_vec = solve(bvp_vec, MIRK4(; optimize = IpoptOptimizer()), dt = 0.05)

        bvp_struct = TwoPointBVProblem(
            f!, (bca!, bcb!), guess, tspan, MyParams([15.0]),
            bcresid_prototype = (zeros(2), zeros(1)), tune_parameters = true
        )
        sol_struct = solve(bvp_struct, MIRK4(; optimize = IpoptOptimizer()), dt = 0.05)

        @test sol_vec.prob.p ≈ [17.09658] atol = 1.0e-4
        @test sol_struct.prob.p isa MyParams
        @test sol_struct.prob.p.params ≈ [17.09658] atol = 1.0e-4
        @test sol_struct.prob.p.params ≈ sol_vec.prob.p atol = 1.0e-10
    end
end

@testset "Convergence with optimization based solver" begin
    using LinearAlgebra, DiffEqDevTools, OptimizationIpopt

    # Only test on inplace problems
    @testset "Problem: $i" for i in (3, 5, 9)
        prob = probArr[i]
        @testset "MIRK$order" for (_, order) in enumerate((2, 3, 4, 5, 6))
            sim = test_convergence(
                dts, prob, mirk_solver(Val(order), optimize = IpoptOptimizer());
                abstol = 1.0e-8, reltol = 1.0e-8
            )
            @test sim.𝒪est[:final] ≈ order atol = testTol
        end

        @testset "MIRK$(order)I" for (_, order) in enumerate((6,))
            sim = test_convergence(
                dts, prob, MIRK6I(; optimize = IpoptOptimizer());
                abstol = 1.0e-8, reltol = 1.0e-8
            )
            @test sim.𝒪est[:final] ≈ order atol = testTol
        end
    end
end

@testset "BVP with inequality constraints" begin
    using BoundaryValueDiffEqMIRK, OptimizationIpopt

    tspan = (0.0, pi / 2)
    function simplependulum!(du, u, p, t)
        θ = u[1]
        dθ = u[2]
        du[1] = dθ
        du[2] = -9.81 * sin(θ)
    end
    function bc!(residual, u, p, t)
        residual[1] = u(pi / 4)[1] + pi / 2
        residual[2] = u(pi / 2)[1] - pi / 2
    end
    prob = BVProblem(
        simplependulum!, bc!, [pi / 2, pi / 2], tspan,
        lcons = [-10.0, -10.0], ucons = [10.0, 10.0]
    )
    sol = @test_nowarn solve(prob, MIRK4(; optimize = IpoptOptimizer()), dt = 0.05)
    @test SciMLBase.successful_retcode(sol)
end

# https://github.com/SciML/BoundaryValueDiffEq.jl/pull/473
@testset "StandardBVProblem optimize path without user lcons/ucons" begin
    # Regression test: previously, `__extract_lcons_ucons` in the Nothing-
    # f_prototype dispatch returned vectors of length N*M (decision-variable
    # length) instead of the actual constraint length L_bc + M*(N-1). This
    # caused a BoundsError in downstream optimizers (e.g. AugLag) that index
    # the constraint Jacobian using `eachindex(lcons)`.
    using BoundaryValueDiffEqMIRK, OptimizationIpopt

    tspan = (0.0, pi / 2)
    function simplependulum!(du, u, p, t)
        du[1] = u[2]
        du[2] = -9.81 * sin(u[1])
    end
    function bc!(residual, u, p, t)
        residual[1] = u(pi / 4)[1] + pi / 2
        residual[2] = u(pi / 2)[1] - pi / 2
    end
    # StandardBVProblem, no lcons/ucons — hits the fallback branch.
    prob = BVProblem(
        simplependulum!, bc!, [pi / 2, pi / 2], tspan
    )
    sol = @test_nowarn solve(prob, MIRK4(; optimize = IpoptOptimizer()), dt = 0.05)
    @test SciMLBase.successful_retcode(sol)
end

@testset "Test initial guess" begin
    tspan = (0.0, 1.0)
    function f!(du, u, p, t)
        cond = 0.002
        vol_heat = 0.2
        du[1] = -u[2] / cond
        du[2] = vol_heat
        du[3] = 0.0
    end
    function bca!(res_a, u_a, p)
        res_a[1] = u_a[2]
        res_a[2] = u_a[1] - 100.0
    end
    function bcb!(res_b, u_b, p)
        tref = 20.0
        res_b[1] = u_b[3] * (u_b[1] - tref) - u_b[2]
    end
    u_guess = [
        [100.0, 0.0, 0.006666666666666668],
        [99.5, 0.020000000000000004, 0.006666666666666668],
        [98.0, 0.04000000000000001, 0.006666666666666668],
        [95.5, 0.060000000000000005, 0.006666666666666668],
        [92.0, 0.08000000000000002, 0.006666666666666668],
        [87.5, 0.1, 0.006666666666666668],
        [82.0, 0.12000000000000001, 0.006666666666666668],
        [75.5, 0.14, 0.006666666666666668],
        [68.0, 0.16000000000000003, 0.006666666666666668],
        [59.49999999999999, 0.18000000000000002, 0.006666666666666668],
        [50.0, 0.2, 0.006666666666666668],
    ]

    bvp1 = TwoPointBVProblem(f!, (bca!, bcb!), u_guess, tspan; bcresid_prototype = (zeros(2), zeros(1)))
    sol1 = solve(bvp1, MIRK4(), dt = 0.1, adaptive = false, nlsolve_kwargs = (; maxiters = 0))
    @test sol1.u == u_guess

    bvp2 = TwoPointBVProblem(f!, (bca!, bcb!), sol1, tspan; bcresid_prototype = (zeros(2), zeros(1)))
    sol2 = solve(bvp2, MIRK4(), dt = 0.1, adaptive = false, nlsolve_kwargs = (; maxiters = 0))
    @test sol2.u == u_guess

    # Ensure the initial guess is not modified in-place
    sol2 = solve(bvp2, MIRK4(), dt = 0.1, adaptive = false)
    @test bvp2.u0.u == u_guess
end

# https://github.com/SciML/BoundaryValueDiffEq.jl/issues/484
# Adaptive mesh refinement on a sufficiently nonlinear BVP must not throw
# UndefRefError. The torus geodesic system is smooth and nonlinear enough
# that the solver decides to refine the mesh.
@testset "Adaptive mesh refinement (issue 484)" begin
    using BoundaryValueDiffEqMIRK

    R = 3.0
    r = 2.0

    function f!(du, u, p, t)
        sinθ, cosθ = sincos(u[1])
        R_θ = R + r * cosθ
        du[1] = u[3]
        du[2] = u[4]
        du[3] = -u[4]^2 * R_θ * sinθ / r
        du[4] = 2 * r * sinθ / R_θ * u[3] * u[4]
    end

    a1 = [0.5, -1.2]
    a2 = [-0.5, 0.3]

    function bc!(residual, u, p, t)
        ua = u(0.0)
        ub = u(1.0)
        residual[1:2] = ua[1:2] - a1
        residual[3:4] = ub[1:2] - a2
    end

    prob = BVProblem(f!, bc!, vcat(a1, zero(a1)), (0.0, 1.0))
    sol = solve(prob, MIRK4(); dt = 0.05)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u[1][1:2] ≈ a1 atol = 1.0e-8
    @test sol.u[end][1:2] ≈ a2 atol = 1.0e-8
end

@testset "Initial guess after mesh redistribution is the previous interpolant" begin
    function f!(du, u, p, t)
        du[1] = u[2]
        du[2] = -exp(u[1])
    end
    function bc!(res, u, p, t)
        res[1] = u(0.0)[1]
        res[2] = u(1.0)[1]
    end
    prob = BVProblem(f!, bc!, [0.0, 0.0], (0.0, 1.0))
    @testset "MIRK$order" for order in (2, 3, 4, 5, 6)
        alg = mirk_solver(Val(order))
        sol_coarse = solve(prob, alg; dt = 0.25, abstol = 1.0e-10, adaptive = false)
        cache = init(prob, alg; dt = 0.25, abstol = 1.0e-10)
        (_, _, controller, _), _ = __split_kwargs(; cache.kwargs...)
        BoundaryValueDiffEqMIRK.__perform_mirk_iteration(cache, 1.0e-10, true, controller)
        @test length(cache.mesh) != length(sol_coarse.t)
        for (i, t) in enumerate(cache.mesh)
            @test cache.y₀.u[i] ≈ sol_coarse(t) atol = 1.0e-12
        end
    end
end

# https://github.com/SciML/BoundaryValueDiffEq.jl/issues/500
# An initial-guess object (previous solution, VectorOfArray, ...) must be
# stripped to a plain vector before being stored in the cache's problem.
# Under RecursiveArrayTools v4 solutions are `AbstractArray`s, so without the
# explicit strip the entire solution type gets embedded in the cache type and
# every downstream method recompiles against it (~20x compile-time blowup).
@testset "Initial-guess object does not leak into cache type (issue 500)" begin
    tspan = (0.0, 1.0)
    function f!(du, u, p, t)
        du[1] = -u[2] / p[1]
        du[2] = p[2]
        du[3] = 0.0
    end
    function bca!(res_a, u_a, p)
        res_a[1] = u_a[2]
        res_a[2] = u_a[1] - 100.0
    end
    function bcb!(res_b, u_b, p)
        res_b[1] = u_b[3] * (u_b[1] - 20.0) - u_b[2]
    end
    u_guess = [[100.0 - 0.5 * i, 0.02 * i, 0.006666666666666668] for i in 0:10]
    p = [0.002, 0.2]
    bvp1 = TwoPointBVProblem(
        f!, (bca!, bcb!), u_guess, tspan, p; bcresid_prototype = (zeros(2), zeros(1))
    )
    sol1 = solve(bvp1, MIRK5(), dt = 0.1, adaptive = false)
    @test SciMLBase.successful_retcode(sol1)

    bvp2 = remake(bvp1, p = [0.0015, 0.03], u0 = sol1)
    cache = init(bvp2, MIRK5(), dt = 0.1, adaptive = false)
    @test cache.prob.u0 isa Vector{Float64}
    sol2 = solve(bvp2, MIRK5(), dt = 0.1, adaptive = false)
    @test SciMLBase.successful_retcode(sol2)

    bvp3 = remake(bvp1, u0 = VectorOfArray(u_guess))
    cache = init(bvp3, MIRK5(), dt = 0.1, adaptive = false)
    @test cache.prob.u0 isa Vector{Float64}
    sol3 = solve(bvp3, MIRK5(), dt = 0.1, adaptive = false)
    @test SciMLBase.successful_retcode(sol3)
end

# The boundary conditions evaluate the solution object (`u(t)`), so the residual holds
# a preallocated `EvalSol`. When the nonlinear solver differentiates the residual
# directly (e.g. a line-search directional derivative), the flattened solution carries
# `ForwardDiff.Dual`s that must not be written into the `Float64` `EvalSol` buffer. This
# reproduces the geodesic BVP on an embedded torus from Manifolds.jl (`solve_chart_log_bvp`).
@testset "Solution-object BC survives Dual residual (issue 566)" begin
    R, r = 3.0, 2.0
    function affine_connection(a, Xc, Yc)
        θ = a[1]
        sinθ, cosθ = sincos(θ)
        Γ¹₂₂ = (R + r * cosθ) * sinθ / r
        Γ²₁₂ = -r * sinθ / (R + r * cosθ)
        return (Xc[2] * Γ¹₂₂ * Yc[2], Γ²₁₂ * (Xc[1] * Yc[2] + Xc[2] * Yc[1]))
    end
    function chart_log_problem!(du, u, p, t)
        a = @view u[1:2]
        dx = @view u[3:4]
        ddx = affine_connection(a, dx, dx)
        du[1] = dx[1]
        du[2] = dx[2]
        du[3] = -ddx[1]
        du[4] = -ddx[2]
        return du
    end

    a1 = [π / 2, -1.0]
    a2 = [-π / 8, π / 2]
    function bc1!(residual, u, p, t)
        ua = u(0.0)
        ub = u(1.0)
        residual[1] = ua[1] - a1[1]
        residual[2] = ua[2] - a1[2]
        residual[3] = ub[1] - a2[1]
        residual[4] = ub[2] - a2[2]
        return residual
    end
    u0 = (p, t) -> vcat(a1 .+ t .* (a2 .- a1), zero(a1))
    bvp = BVProblem(chart_log_problem!, bc1!, u0, (0.0, 1.0))
    sol = solve(bvp, MIRK4(); dt = 0.05)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u[1][1:2] ≈ a1
    @test sol.u[end][1:2] ≈ a2
end
