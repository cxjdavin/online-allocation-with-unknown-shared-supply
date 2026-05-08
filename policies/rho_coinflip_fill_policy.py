# Standard library imports

# Third-party imports
import numpy as np
from numpy.typing import NDArray

# Local imports
from policies.abstract_ossa_policy import AbstractOSSAPolicy

class RhoCoinFlipFillPolicy(AbstractOSSAPolicy):
    def __init__(
        self,
        n: int,
        p: float,
        w: NDArray[np.float64],
        b: NDArray[np.int_],
        c: NDArray[np.int_],
        rho: float,
        rng_seed: int = 42
    ) -> None:
        super().__init__(n, p, w, b, c)
        self.rho = rho
        self.rng = np.random.default_rng(rng_seed)

    def _handle_demand(self, unmet_demand: NDArray[np.int_]) -> NDArray[np.int_]:
        mask = self.rng.random(self.n) < self.rho
        requests = np.where(mask, np.maximum(0, self.b - self.k), 0)
        return requests
