# Standard library imports

# Third-party imports
import numpy as np
from numpy.typing import NDArray

# Local imports
from policies.abstract_ossa_policy import AbstractOSSAPolicy
from policies.gpa_policy import GammaProportionalAllocationPolicy

class LearningAugmentedGammaProportionalAllocationPolicy(AbstractOSSAPolicy):
    def __init__(
        self,
        n: int,
        p: float,
        w: NDArray[np.float64],
        b: NDArray[np.int_],
        c: NDArray[np.int_],
        s_hat: float,
        D_hat: NDArray[np.int_],
        lam: float
    ) -> None:
        super().__init__(n, p, w, b, c)
        assert 0 < lam <= 1/3
        assert np.all(w > 0)

        # Compute net demand
        N_hat = np.maximum(0, D_hat - b).astype(np.float64)

        # Compute i_star_hat and zeta_hat
        if s_hat >= N_hat.sum():
            i_star_hat = n-1
            zeta_hat = 1.0
        else:
            prefix_N = 0.0
            i_star_hat = n-1
            for i in range(n):
                if prefix_N + N_hat[i] >= s_hat:
                    i_star_hat = i
                    break
                prefix_N += N_hat[i]
            assert N_hat[i_star_hat] > 0
            zeta_hat = (s_hat - prefix_N) / N_hat[i_star_hat]

        # Compute tau and bounds
        tau = (np.sqrt(1.0 + lam) - np.sqrt(lam)) ** 2
        upper = np.minimum(1, tau * p * c / w)
        lower = np.minimum(1, lam * p * c / w)

        # Compute gamma
        gamma = np.empty(n, dtype=np.float64)
        gamma[:i_star_hat] = upper[:i_star_hat]
        gamma[i_star_hat] = np.clip(zeta_hat, lower[i_star_hat], upper[i_star_hat])
        gamma[i_star_hat + 1:] = lower[i_star_hat + 1:]

        # Invoke GPA with computed gamma
        self.policy = GammaProportionalAllocationPolicy(
            n, p, w, b, c, gamma
        )

    # ------------------------------
    # Pass all functionality through the derived GPA policy
    # ------------------------------
    def receive_resupply(self, resupply: NDArray[np.int_]) -> None:
        return self.policy.receive_resupply(resupply)

    def act(self, demand: NDArray[np.int_]) -> NDArray[np.int_]:
        return self.policy.act(demand)

    def _handle_resupply(self, resupply: NDArray[np.int_]) -> None:
        return self.policy._handle_resupply(resupply)

    def _handle_demand(self, unmet_demand: NDArray[np.int_]) -> NDArray[np.int_]:
        return self.policy._handle_demand(unmet_demand)
