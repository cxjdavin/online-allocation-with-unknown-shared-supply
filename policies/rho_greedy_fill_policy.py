# Standard library imports

# Third-party imports
import numpy as np
from numpy.typing import NDArray

# Local imports
from policies.abstract_ossa_policy import AbstractOSSAPolicy

class RhoGreedyFillPolicy(AbstractOSSAPolicy):
    def __init__(
        self,
        n: int,
        p: float,
        w: NDArray[np.float64],
        b: NDArray[np.int_],
        c: NDArray[np.int_],
        rho: float
    ) -> None:
        super().__init__(n, p, w, b, c)
        self.rho = rho

    def _handle_demand(self, unmet_demand: NDArray[np.int_]) -> NDArray[np.int_]:
        # Request to match L = rho * D
        requests = np.maximum(0, self.rho * self.D - self.L).astype(np.int_)
        return requests
