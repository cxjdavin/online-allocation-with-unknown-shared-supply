# Standard library imports

# Third-party imports
import numpy as np
from numpy.typing import NDArray

# Local imports
from policies.abstract_ossa_policy import AbstractOSSAPolicy

class AlwaysFillPolicy(AbstractOSSAPolicy):
    def __init__(
        self,
        n: int,
        p: float,
        w: NDArray[np.float64],
        b: NDArray[np.int_],
        c: NDArray[np.int_]
    ) -> None:
        super().__init__(n, p, w, b, c)

    def _handle_demand(self, unmet_demand: NDArray[np.int_]) -> NDArray[np.int_]:
        # Always fill up to b_i at each site i
        deficit = np.maximum(0, self.b - self.k)
        requests = (self.c * np.ceil(deficit / self.c)).astype(np.int_)
        return requests
