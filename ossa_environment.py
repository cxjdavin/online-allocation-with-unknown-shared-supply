# Standard library imports

# Third-party imports
import numpy as np
from numpy.typing import NDArray

# Local imports
from policies.optimal_offline_policy import OptimalOfflinePolicy
from policies.gpa_policy import GammaProportionalAllocationPolicy
from policies.always_fill_policy import AlwaysFillPolicy
from policies.rho_greedy_fill_policy import RhoGreedyFillPolicy
from policies.rho_coinflip_fill_policy import RhoCoinFlipFillPolicy
from policies.backlog_policy import BacklogPolicy
from policies.la_gpa_policy import LearningAugmentedGammaProportionalAllocationPolicy

class OSSA:
    def __init__(
        self,
        n: int,
        p: float,
        w: NDArray[np.float64],
        b: NDArray[np.int_],
        c: NDArray[np.int_],
        s: int,
        all_demands: NDArray[np.int_],
        rng_seed: int = 42
    ) -> None:
        self.rng = np.random.default_rng(rng_seed)

        # Data checks
        assert n >= 1
        assert p >= 0
        assert w.shape == (n,)
        assert b.shape == (n,)
        assert c.shape == (n,)
        assert all_demands.ndim == 2
        assert all_demands.shape[1] == n
        assert np.all(w <= p * c)
        assert np.all(b >= 0)
        assert np.all(c >= 1)
        assert s >= 0
        assert np.all(all_demands >= 0)
        assert np.all(all_demands <= b)

        # Create ordering so that w_i / c_i is non-decreasing
        self.ordering = np.argsort(w / c)

        # Store OSSA instance parameters (in sorted ordering)
        self.n = n
        self.p = p
        self.w = w[self.ordering]
        self.b = b[self.ordering]
        self.c = c[self.ordering]
        self.s = s
        self.all_demands = all_demands[:, self.ordering]

    def generate_noisy_advice(self, eps: float, max_iter: int = 100) -> tuple[int, NDArray[np.int_]]:
        assert eps >= 0
        D = self.all_demands.sum(axis=0)
        if eps == 0:
            return self.s, D.astype(np.int_)
        else:
            noise = self.rng.random(size=self.n+1)
            
            def make_advice(scale: float) -> tuple[int, NDArray[np.int_]]:
                s_hat = max(0.0, self.s + scale * noise[-1])
                D_hat = np.maximum(0, D + scale * noise[:-1]).astype(np.int_)
                return s_hat, D_hat
            
            def compute_error(scale: float) -> float:
                s_hat, D_hat = make_advice(scale)
                return abs(self.s - s_hat) + np.abs(D - D_hat).sum()

            lo, hi = 0.0, 1.0
            while compute_error(hi) < eps:
                hi *= 2.0
            
            best_scale = hi
            best_gap = abs(compute_error(hi) - eps)

            for _ in range(max_iter):
                mid = 0.5 * (lo + hi)
                err = compute_error(mid)
                gap = abs(err - eps)
                if gap < best_gap:
                    best_scale = mid
                    best_gap = gap
                if err < eps:
                    lo = mid
                else:
                    hi = mid
            return make_advice(best_scale)
            
    def run_policy(self, policy_str: str) -> dict[str, float]:
        # Setup policy
        if policy_str == "OPT":
            policy = OptimalOfflinePolicy(self.n, self.p, self.w, self.b, self.c, self.s, self.all_demands)
        elif policy_str == "GPA":
            gamma = np.ones(self.n)
            positive_indices = self.w > 0
            gamma[positive_indices] = np.minimum(1, self.p * self.c[positive_indices] / (3 * self.w[positive_indices]))
            policy = GammaProportionalAllocationPolicy(self.n, self.p, self.w, self.b, self.c, gamma)
        elif policy_str == "AlwaysFill":
            policy = AlwaysFillPolicy(self.n, self.p, self.w, self.b, self.c)
        elif policy_str == "RhoGreedy":
            total_demand = np.sum(self.all_demands)
            rho = 1.0 if total_demand == 0 else min(1.0, self.s / total_demand)
            policy = RhoGreedyFillPolicy(self.n, self.p, self.w, self.b, self.c, rho)
        elif policy_str == "RhoCoinFlip":
            total_demand = np.sum(self.all_demands)
            rho = 1.0 if total_demand == 0 else min(1.0, self.s / total_demand)
            policy = RhoCoinFlipFillPolicy(self.n, self.p, self.w, self.b, self.c, rho)
        elif policy_str == "Backlog":
            policy = BacklogPolicy(self.n, self.p, self.w, self.b, self.c)
        elif policy_str[:6] == "LA_GPA":
            params = policy_str.split('_')
            lam = max(1e-6, float(params[2]))
            eps = float(params[3])
            eps_abs = eps * self.s
            s_hat, D_hat = self.generate_noisy_advice(eps=eps_abs)
            policy = LearningAugmentedGammaProportionalAllocationPolicy(self.n, self.p, self.w, self.b, self.c, s_hat, D_hat, lam)
        else:
            raise NotImplementedError(f"Policy {policy_str} not supported")

        # Run and evaluate policy
        transport_cost = 0.0
        penalty_cost = 0.0
        global_supply = self.s
        current_stock = self.b.copy()
        for t in range(len(self.all_demands)):
            demand = self.all_demands[t]

            # Incur penalty for unmet supply
            penalty_cost += self.p * np.maximum(0, demand - current_stock).sum()

            # Update stock at each site
            current_stock = np.maximum(0, current_stock - demand)

            # Compute policy resupply requests
            requests = policy.act(demand)
            assert requests.shape == (self.n, )
            assert np.all(requests >= 0)
            assert np.issubdtype(requests.dtype, np.integer)

            # Try to satisfy resupply requests up until global supply runs out
            resupply = np.zeros(self.n, dtype=np.int_)
            for i in range(self.n):
                resupply[i] = min(global_supply, requests[i])
                global_supply -= resupply[i]

                # Incur transport cost
                transport_cost += self.w[i] * np.ceil(resupply[i] / self.c[i])

            # Update stock at each site
            current_stock += resupply
            policy.receive_resupply(resupply)

        return {
            "total": transport_cost + penalty_cost,
            "transport": transport_cost,
            "penalty": penalty_cost
        }
