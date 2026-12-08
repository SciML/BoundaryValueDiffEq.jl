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
        @test sol(1.0)[1] ≈ exp(1) atol = 1.0e-2
        @test sol(0.5)[2] ≈ 1.0 atol = 1.0e-4
    end
end

# Integrate `g` over each mesh interval, `g(θ, i)` being a polynomial of degree ≤ 5 in the
# relative position θ (three-point Gauss-Legendre is exact for it).
function gauss_integral(g, t)
    nodes = (0.5 - sqrt(15) / 10, 0.5, 0.5 + sqrt(15) / 10)
    weights = (5 / 18, 4 / 9, 5 / 18)
    return sum((t[i + 1] - t[i]) * sum(weights .* g.(nodes, i)) for i in 1:(length(t) - 1))
end

@testset "Adaptive mesh refinement with control variables" begin
    using OptimizationIpopt

    # min ∫(κ²x² + u²)/2 dt with x' = u, x(0) = 1. The optimal control decays like
    # exp(-κt), so the discretization error is concentrated near t = 0.
    κ = 5.0
    lq_f!(du, u, p, t) = (du[1] = u[3]; du[2] = (κ^2 * u[1]^2 + u[3]^2) / 2; nothing)
    lq_bc!(res, u, p, t) = (res[1] = u(0.0)[1] - 1; res[2] = u(0.0)[2]; nothing)
    lq_fun = BVPFunction(
        lq_f!, lq_bc!; cost = (u, p) -> u(1.0)[2], f_prototype = zeros(2),
        bcresid_prototype = zeros(2)
    )
    lq_prob = BVProblem(
        lq_fun, [1.0, 0.0, 0.0], (0.0, 1.0); lb = fill(-10.0, 3), ub = fill(10.0, 3)
    )
    states(sol) = [u[1] for u in sol.u]
    controls(sol) = [u[3] for u in sol.u]

    # The control is linear on every subinterval, so x is its exact integral.
    function integration_error(sol)
        x, u, h = states(sol), controls(sol), diff(sol.t)
        return maximum(abs, diff(x) .- h .* (u[1:(end - 1)] .+ u[2:end]) ./ 2)
    end
    # Cost state reached by the returned piecewise-linear control.
    function exact_cost(sol)
        x, u, h = states(sol), controls(sol), diff(sol.t)
        return gauss_integral(sol.t) do θ, i
            uθ = (1 - θ) * u[i] + θ * u[i + 1]
            xθ = x[i] + h[i] * (θ * u[i] + θ^2 / 2 * (u[i + 1] - u[i]))
            return (κ^2 * xθ^2 + uθ^2) / 2
        end
    end

    abstol = 1.0e-4
    @testset "$(nameof(alg))" for alg in (MIRK2, MIRK3, MIRK4, MIRK5, MIRK6, MIRK6I)
        sol = solve(lq_prob, alg(; optimize = IpoptOptimizer()); dt = 0.25, adaptive = false)
        @test SciMLBase.successful_retcode(sol)
        # Ipopt's default constraint tolerance is 1e-8.
        @test integration_error(sol) < 1.0e-7

        sol = solve(lq_prob, alg(; optimize = IpoptOptimizer()); dt = 0.25, abstol)
        @test SciMLBase.successful_retcode(sol)
        @test integration_error(sol) < 1.0e-7
        # The defect is relative to 1 + |f|, with |f| ≤ (κ² + κ²) / 2 for the cost state.
        @test sol.u[end][2] ≈ exact_cost(sol) atol = abstol * (1 + κ^2)
        # MIRK5 and higher integrate these dynamics exactly, so only the lower orders
        # have a defect to refine on.
        if alg in (MIRK2, MIRK3, MIRK4)
            @test length(sol.t) > 5
            @test count(<(0.5), sol.t) > count(>(0.5), sol.t)
        end
    end

    @testset "$(nameof(typeof(controller))) is rejected" for controller in (
            GlobalErrorControl(), SequentialErrorControl(), HybridErrorControl(),
        )
        @test_throws ArgumentError solve(
            lq_prob, MIRK4(; optimize = IpoptOptimizer()); dt = 0.25, controller
        )
    end
end

# https://github.com/SciML/BoundaryValueDiffEq.jl/issues/665
@testset "Adaptive rocket launching problem" begin
    using OptimizationIpopt
    h_0, v_0, m_0, m_T, g_0, h_c = 1.0, 0.0, 1.0, 0.6, 1.0, 500.0
    c = 0.5 * sqrt(g_0 * h_0)
    D_c = 0.5 * 620 * m_0 / g_0
    u_t_max = 3.5 * g_0 * m_0
    drag(x_h, x_v) = D_c * x_v^2 * exp(-h_c * (x_h - h_0) / h_0)
    g(x_h) = g_0 * (h_0 / x_h)^2
    function rocket!(du, u, p, t)
        x_v, x_h, x_m, u_t = u[1], u[2], u[3], u[4]
        du[1] = (u_t - drag(x_h, x_v)) / x_m - g(x_h)
        du[2] = x_v
        du[3] = -u_t / c
        return nothing
    end
    function bc!(res, u, p, t)
        res[1] = u(0.0)[1] - v_0
        res[2] = u(0.0)[2] - h_0
        res[3] = u(0.0)[3] - m_0
        res[4] = u(0.2)[4]
        return nothing
    end
    bca!(res, ua, p) = (res[1] = ua[1] - v_0; res[2] = ua[2] - h_0; res[3] = ua[3] - m_0; nothing)
    bcb!(res, ub, p) = (res[1] = ub[4]; nothing)
    cost(u, p) = -u(0.2)[2]
    u0 = [v_0, h_0, m_T, 3.0]
    lb, ub = [0.0, h_0, m_T, 0.0], [Inf, Inf, m_0, u_t_max]

    # RK4 integration of the states under the returned piecewise-linear thrust; returns
    # the largest deviation from the returned states at the mesh points.
    function state_error(sol; substeps = 100)
        x = sol.u[1][1:3]
        err = 0.0
        for i in 1:(length(sol.t) - 1)
            h = (sol.t[i + 1] - sol.t[i]) / substeps
            rhs = function (x, θ)
                du = zeros(3)
                thrust = (1 - θ) * sol.u[i][4] + θ * sol.u[i + 1][4]
                rocket!(du, [x; thrust], nothing, 0.0)
                return du
            end
            for j in 0:(substeps - 1)
                θ, Δθ = j / substeps, 1 / substeps
                k₁ = rhs(x, θ)
                k₂ = rhs(x .+ h / 2 .* k₁, θ + Δθ / 2)
                k₃ = rhs(x .+ h / 2 .* k₂, θ + Δθ / 2)
                k₄ = rhs(x .+ h .* k₃, θ + Δθ)
                x = x .+ h / 6 .* (k₁ .+ 2 .* k₂ .+ 2 .* k₃ .+ k₄)
            end
            err = max(err, maximum(abs, x .- sol.u[i + 1][1:3]))
        end
        return err
    end

    probs = [
        "multipoint" => BVProblem(
            BVPFunction(rocket!, bc!; cost, f_prototype = zeros(3)), u0, (0.0, 0.2); lb, ub
        ),
        "two-point" => TwoPointBVProblem(
            BVPFunction(
                rocket!, (bca!, bcb!); cost, f_prototype = zeros(3),
                bcresid_prototype = (zeros(3), zeros(1)), twopoint = Val(true)
            ), u0, (0.0, 0.2); lb, ub
        ),
    ]
    @testset "$name" for (name, prob) in probs
        sol = solve(prob, MIRK4(; optimize = IpoptOptimizer()); dt = 0.02, adaptive = true)
        @test SciMLBase.successful_retcode(sol)
        @test length(sol.t) > 11
        @test state_error(sol) < 1.0e-5
        # Maximum altitude printed by JuMP's rocket control tutorial (same data and final
        # time, 1000 first-order steps), hence the 1e-4 tolerance.
        # https://jump.dev/JuMP.jl/stable/tutorials/nonlinear/rocket_control/
        @test sol.u[end][2] ≈ 1.01278 atol = 1.0e-4
    end
end
