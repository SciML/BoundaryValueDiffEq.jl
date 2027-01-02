using BoundaryValueDiffEqMIRK
import SciMLBase
using SciMLBase: BVPFunction, BVProblem, TwoPointBVProblem, solve
using Test

@testset "Rocket launching problem" begin
    using OptimizationIpopt
    h_0 = 1                      # Initial height
    v_0 = 0                      # Initial velocity
    m_0 = 1.0                    # Initial mass
    m_T = 0.6                    # Final mass
    g_0 = 1                      # Gravity at the surface
    h_c = 500                    # Used for drag
    c = 0.5 * sqrt(g_0 * h_0)    # Thrust-to-fuel mass
    D_c = 0.5 * 620 * m_0 / g_0  # Drag scaling
    u_t_max = 3.5 * g_0 * m_0    # Maximum thrust
    T_max = 0.2                  # Number of seconds
    T = 200                      # Number of time steps
    Δt = 0.2 / T                 # Time per discretized step

    tspan = (0.0, 0.2)
    drag(x_h, x_v) = D_c * x_v^2 * exp(-h_c * (x_h - h_0) / h_0)
    g(x_h) = g_0 * (h_0 / x_h)^2
    function rocket_launch!(du, u, p, t)
        # u_t is the control variable (thrust)
        x_v, x_h, x_m, u_t = u[1], u[2], u[3], u[4]
        du[1] = (u_t - drag(x_h, x_v)) / x_m - g(x_h)
        du[2] = x_v
        du[3] = -u_t / c
    end
    function rocket_launch_bc!(res, u, p, t)
        res[1] = u(0.0)[1] - v_0
        res[2] = u(0.0)[2] - h_0
        res[3] = u(0.0)[3] - m_0
        res[4] = u(0.2)[4] - 0.0
    end
    function rocket_launch_bc_a!(res, ua, p)
        res[1] = ua[1] - v_0
        res[2] = ua[2] - h_0
        res[3] = ua[3] - m_0
    end
    function rocket_launch_bc_b!(res, ub, p)
        res[1] = ub[4] - 0.0
    end
    cost_fun(u, p) = -u(0.2)[2] #Final altitude x_h. To minimize, only temporary, need to use temporary solution interpolation here similar to what we do in boundary condition evaluations.
    u0 = [v_0, h_0, m_T, 3.0]
    rocket_launch_fun_mp = BVPFunction(
        rocket_launch!, rocket_launch_bc!; cost = cost_fun, f_prototype = zeros(3)
    )
    rocket_launch_prob_mp = BVProblem(
        rocket_launch_fun_mp, u0, tspan;
        lb = [0.0, h_0, m_T, 0.0], ub = [Inf, Inf, m_0, u_t_max]
    )
    sol = solve(rocket_launch_prob_mp, MIRK4(; optimize = IpoptOptimizer()); dt = Δt, adaptive = false)
    @test SciMLBase.successful_retcode(sol)

    rocket_launch_fun_tp = BVPFunction(
        rocket_launch!, (rocket_launch_bc_a!, rocket_launch_bc_b!);
        cost = cost_fun, f_prototype = zeros(3),
        bcresid_prototype = (zeros(3), zeros(1)), twopoint = Val(true)
    )
    rocket_launch_prob_tp = TwoPointBVProblem(
        rocket_launch_fun_tp, u0, tspan;
        lb = [0.0, h_0, m_T, 0.0], ub = [Inf, Inf, m_0, u_t_max]
    )
    sol = solve(rocket_launch_prob_tp, MIRK4(; optimize = IpoptOptimizer()); dt = Δt, adaptive = false)
    @test SciMLBase.successful_retcode(sol)
end

@testset "Constrained interpolation without control variables" begin
    using OptimizationIpopt

    function constrained_f!(du, u, p, t)
        du[1] = u[2]
        du[2] = u[1]
    end

    function constrained_bc!(res, u, p, t)
        res[1] = u(0.0)[1] - 1
        res[2] = u(1.0)[1]
    end

    for constrained_fun in (
            BVPFunction(constrained_f!, constrained_bc!),
            BVPFunction(constrained_f!, constrained_bc!; f_prototype = zeros(2)),
        )
        constrained_prob = BVProblem(
            constrained_fun, [0.0, 0.0], (0.0, 1.0); lb = [-10.0, -10.0], ub = [10.0, 10.0]
        )
        sol = solve(constrained_prob, MIRK4(; optimize = IpoptOptimizer()); dt = 0.01)

        @test SciMLBase.successful_retcode(sol)
        @test sol(0.5) ≈ [sinh(0.5) / sinh(1.0), -cosh(0.5) / sinh(1.0)] rtol = 1.0e-4
    end
end

@testset "Fixed-mesh interpolation with a varying control" begin
    using OptimizationIpopt

    # Minimize ∫(u - t)^2/2 dt with x′ = u and x(0) = x(1) = 0.
    # The optimum has u(t) = t - 1/2 and x(t) = t(t - 1)/2.
    linear_f!(du, u, p, t) = (du[1] = u[3]; du[2] = (u[3] - t)^2 / 2; nothing)
    linear_bca!(res, ua, p) = (res[1] = ua[1]; res[2] = ua[2]; nothing)
    linear_bcb!(res, ub, p) = (res[1] = ub[1]; nothing)
    linear_cost(u, p) = u(1.0)[2]
    linear_fun = BVPFunction(
        linear_f!, (linear_bca!, linear_bcb!); cost = linear_cost,
        f_prototype = zeros(2), bcresid_prototype = (zeros(2), zeros(1)), twopoint = Val(true)
    )
    linear_prob = TwoPointBVProblem(
        linear_fun, [0.0, 0.0, 0.0], (0.0, 1.0);
        lb = [-Inf, -Inf, -10.0], ub = [Inf, Inf, 10.0]
    )
    linear_sol = solve(
        linear_prob, MIRK4(; optimize = IpoptOptimizer()); dt = 0.05, adaptive = false
    )
    @test SciMLBase.successful_retcode(linear_sol)
    @test linear_sol(0.37)[1] ≈ 0.37 * (0.37 - 1) / 2 atol = 1.0e-6
    @test linear_sol(0.37)[3] ≈ 0.37 - 0.5 atol = 1.0e-6
    @test linear_sol([0.37, 0.63], Val{1}; idxs = 1).u ≈ [-0.13, 0.13] atol = 1.0e-6
    @test linear_sol(0.37, Val{1}; idxs = 3) ≈ 1.0 atol = 1.0e-6
    @test linear_sol.u[end][2] ≈ 1 / 8 atol = 1.0e-8
end

@testset "Fixed-mesh MIRK4 preserves the bounded-control mesh solution" begin
    using OptimizationIpopt

    exact_x(t) = 0.01 + (t - 0.75)^2 + (t - 0.75)^4
    function f!(du, u, p, t)
        du[1] = 2 * (t - 0.75) + 4 * (t - 0.75)^3
        du[2] = sqrt(u[1]) * u[3]
        return nothing
    end
    bca!(r, u, p) = (r[1] = u[1] - exact_x(0.0); r[2] = u[2]; nothing)
    bcb!(r, u, p) = (r[1] = u[3] - 1; nothing)
    cost(u, p) = -u(1.0)[2]
    f = BVPFunction(
        f!, (bca!, bcb!); cost, f_prototype = zeros(2),
        bcresid_prototype = (zeros(2), zeros(1)), twopoint = Val(true)
    )
    prob = TwoPointBVProblem(
        f, [exact_x(0.0), 0.0, 1.0], (0.0, 1.0);
        lb = [-Inf, -Inf, 0.0], ub = [Inf, Inf, 1.0]
    )
    sol = solve(prob, MIRK4(; optimize = IpoptOptimizer()); dt = 1.0, adaptive = false)
    @test SciMLBase.successful_retcode(sol)
    @test sol.t == [0.0, 1.0]
    @test first.(sol.u) ≈ exact_x.(sol.t) atol = 1.0e-8
    @test sol(0.0) == sol.u[1]
    @test sol(1.0) == sol.u[end]
    @test_throws DomainError sol(0.4)
end

@testset "Structural constraint-Jacobian pattern on the optimization path" begin
    using OptimizationIpopt

    # x' = x u, x(0) = 1, maximize x(1) with |u| <= 1: the optimum is u ≡ 1, x(1) = e.
    # ∂(x u)/∂u = x vanishes at the all-zero guess, so a pattern detected there drops
    # the control columns and the optimizer converges to u ≡ 0.
    bilinear_f!(du, u, p, t) = (du[1] = u[1] * u[2]; nothing)
    branching_f!(du, u, p, t) = (du[1] = u[1] > 0 ? u[1] * u[2] : -u[1] * u[2]; nothing)
    bilinear_bc!(res, u, p, t) = (res[1] = u(0.0)[1] - 1; nothing)
    bilinear_bca!(res, ua, p) = (res[1] = ua[1] - 1; nothing)
    bilinear_bcb!(res, ub, p) = (res[1] = ub[2] - 1; nothing)
    bilinear_cost(u, p) = -u(1.0)[1]
    tspan = (0.0, 1.0)
    lb, ub = [-Inf, -1.0], [Inf, 1.0]

    problems = [
        "multipoint" => BVProblem(
            BVPFunction(
                bilinear_f!, bilinear_bc!; cost = bilinear_cost, f_prototype = zeros(1),
                bcresid_prototype = zeros(1)
            ), [0.0, 0.0], tspan; lb, ub
        ),
        "two-point" => TwoPointBVProblem(
            BVPFunction(
                bilinear_f!, (bilinear_bca!, bilinear_bcb!); cost = bilinear_cost,
                f_prototype = zeros(1), bcresid_prototype = (zeros(1), zeros(1)),
                twopoint = Val(true)
            ), [0.0, 0.0], tspan; lb, ub
        ),
        # Value-dependent control flow in `f` must not break sparsity detection.
        "branching RHS" => BVProblem(
            BVPFunction(
                branching_f!, bilinear_bc!; cost = bilinear_cost, f_prototype = zeros(1),
                bcresid_prototype = zeros(1)
            ), [1.0, 0.5], tspan; lb, ub
        ),
    ]
    @testset "$name" for (name, prob) in problems
        sol = solve(prob, MIRK4(; optimize = IpoptOptimizer()); dt = 0.05, adaptive = false)
        @test SciMLBase.successful_retcode(sol)
        @test sol(0.37) ≈ [exp(0.37), 1.0] atol = 1.0e-6
        @test sol(1.0)[1] ≈ exp(1) atol = 1.0e-2
        @test sol(0.5)[2] ≈ 1.0 atol = 1.0e-4
    end
end
