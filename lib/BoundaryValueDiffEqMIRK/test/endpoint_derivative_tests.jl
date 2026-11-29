@testitem "MIRK boundary callback endpoint derivatives" begin
    using ADTypes: AutoFiniteDiff
    import BoundaryValueDiffEqMIRK as MIRK
    using BoundaryValueDiffEqCore: BVPJacobianAlgorithm
    using SciMLBase: BVProblem, init, solve, successful_retcode
    using Test

    for alg in (MIRK.MIRK2(), MIRK.MIRK3(), MIRK.MIRK4(), MIRK.MIRK5(), MIRK.MIRK6())
        @testset "Unit slopes with $(nameof(typeof(alg)))" begin
            unit_rhs!(du, u, p, t) = (du[1] = 1)
            value_bc!(res, u, p, t) = (res[1] = u(0.0)[1])
            prob = BVProblem(unit_rhs!, value_bc!, (p, t) -> [t], (0.0, 1.0))
            cache = init(prob, alg; dt = 0.25, adaptive = false)

            # The exact stages for y(t) = t are one for every method.
            foreach(k -> fill!(k.du, 1), cache.k_discrete)
            foreach(k -> fill!(k, 1), cache.k_interp.u)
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
