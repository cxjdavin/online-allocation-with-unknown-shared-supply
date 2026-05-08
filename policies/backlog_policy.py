# Standard library imports

# Third-party imports
import numpy as np
from numpy.typing import NDArray

# Local imports
from policies.abstract_ossa_policy import AbstractOSSAPolicy

class BacklogPolicy(AbstractOSSAPolicy):
    def __init__(
        self,
        n: int,
        p: float,
        w: NDArray[np.float64],
        b: NDArray[np.int_],
        c: NDArray[np.int_],
    ) -> None:
        super().__init__(n, p, w, b, c)
        self.backlog = np.zeros(n)

    def _handle_resupply(self, resupply: NDArray[np.int_]) -> None:
        self.backlog[resupply > 0] = 0

    def _handle_demand(self, unmet_demand: NDArray[np.int_]) -> NDArray[np.int_]:
        self.backlog += self.p * unmet_demand

        deficit = np.maximum(0, self.b - self.k)
        triggered = self.backlog >= self.w

        requests = np.zeros(self.n, dtype=np.int_)
        requests[triggered] = (
            self.c[triggered] * np.ceil(deficit[triggered] / self.c[triggered])
        ).astype(np.int_)
        return requests
