# Standard library imports

# Third-party imports
import numpy as np
from numpy.typing import NDArray

# Local imports
from policies.abstract_ossa_policy import AbstractOSSAPolicy

class OptimalOfflinePolicy(AbstractOSSAPolicy):
    def __init__(
        self,
        n: int,
        p: float,
        w: NDArray[np.float64],
        b: NDArray[np.int_],
        c: NDArray[np.int_],
        s: int,
        all_demands: NDArray[np.int_]
    ) -> None:
        super().__init__(n, p, w, b, c)
        
        # Greedily satisfy demand from increasing index
        self.one_shot_supply = np.zeros(self.n, dtype=np.int_)
        remaining_s = s
        net_demands = np.maximum(0, all_demands.sum(axis=0) - self.k)
        for i in range(self.n):
            amount = min(remaining_s, net_demands[i])
            self.one_shot_supply[i] = amount
            remaining_s -= amount

    def _handle_demand(self, unmet_demand: NDArray[np.int_]) -> NDArray[np.int_]:
        if self.t == 1:
            return self.one_shot_supply
        else:
            return np.zeros(self.n, dtype=np.int_)
