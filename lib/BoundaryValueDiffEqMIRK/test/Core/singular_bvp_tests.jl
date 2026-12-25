using BoundaryValueDiffEqMIRK
import SciMLBase
using SciMLBase: TwoPointBVProblem, solve
using Test

@testset "Singular BVP" begin
    using LinearAlgebra

    for order in (2, 3, 4, 5, 6)
        s = Symbol("MIRK$(order)")
        @eval mirk_solver(::Val{$order}, args...; kwargs...) = $(s)(args...; kwargs...)
    end

    # Lane-Emden equation of index 1:
    # y'' + (2/t)*y' + y = 0, y(0) = 1, y'(0) = 0
    # The exact solution is y(t) = sin(t)/t (with limit y(0) = 1)
    #
    # In first-order form: y[1]' = y[2], y[2]' = -y[1] - (2/t)*y[2]
    # This can be written as y' = S*y/t + f(t,y) where:
    # S = [0 0; 0 -2] and f(t,y) = [y[2]; -y[1]]

    function lane_emden!(du, u, p, t)
        du[1] = u[2]
        du[2] = -u[1]  # The -2*u[2]/t term is handled by singular_term
    end
    function lane_emden(u, p, t)
        return [u[2]; -u[1]]
    end

    function lane_emden_bc_a!(resid, ua, p)
        resid[1] = ua[1] - 1.0  # y(0) = 1
    end
    function lane_emden_bc_b!(resid, ub, p)
        resid[1] = ub[1] - sin(1.0)  # y(1) = sin(1) ≈ 0.8415
    end

    lane_emden_bc_a(ua, p) = ua[1] - 1.0
    lane_emden_bc_b(ub, p) = ub[1] - sin(1.0)

    function lane_emden_reference(t)
        return iszero(t) ? (1.0, 0.0) : (sin(t) / t, (t * cos(t) - sin(t)) / t^2)
    end

    # The singular term matrix S
    S = [0.0 0.0; 0.0 -2.0]

    tspan = (0.0, 1.0)
    u0 = [1.0, 0.0]
    bcresid_prototype = (zeros(1), zeros(1))

    prob_iip = TwoPointBVProblem(
        lane_emden!, (lane_emden_bc_a!, lane_emden_bc_b!), u0, tspan; bcresid_prototype, singular_term = S
    )
    prob_oop = TwoPointBVProblem(
        lane_emden, (lane_emden_bc_a, lane_emden_bc_b), u0, tspan; bcresid_prototype, singular_term = S
    )

    # Test the singular collocation equations at the fixed mesh nodes.
    @testset "MIRK solvers with singular term" for prob in (prob_iip, prob_oop)
        for order in (3, 4, 5, 6)
            sol = solve(prob, mirk_solver(Val(order)); dt = 0.01, adaptive = false)
            @test SciMLBase.successful_retcode(sol)
            errors = map(sol.u, sol.t) do u, t
                u .- lane_emden_reference(t)
            end
            @test maximum(error -> abs(error[1]), errors) < 2.0e-5
            @test maximum(error -> abs(error[2]), errors) < 1.0e-3
        end
    end
end
