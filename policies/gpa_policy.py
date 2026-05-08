# Standard library imports

# Third-party imports
import numpy as np
from numpy.typing import NDArray

# Local imports
from policies.abstract_ossa_policy import AbstractOSSAPolicy

class GammaProportionalAllocationPolicy(AbstractOSSAPolicy):
    def __init__(
        self,
        n: int,
        p: float,
        w: NDArray[np.float64],
        b: NDArray[np.int_],
        c: NDArray[np.int_],
        gamma: NDArray[np.float64]
    ) -> None:
        super().__init__(n, p, w, b, c)
        assert np.all(gamma >= 0)
        assert np.all(gamma <= 1)
        self.gamma = gamma

    def _handle_demand(self, unmet_demand: NDArray[np.int_]) -> NDArray[np.int_]:
        # Compute requests based on R^t
        requests = np.array([
            int(self.c[i] * np.ceil( (self.b[i] - self.k[i]) / self.c[i]))
            if self.k[i] < self.b[i] and self.L[i] <= self.gamma[i] * self.D[i]
            else 0
            for i in range(self.n)
        ]).astype(np.int_)
        return requests
