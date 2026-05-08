# Standard library imports
from abc import ABC, abstractmethod

# Third-party imports
import numpy as np
from numpy.typing import NDArray

# Local imports

class AbstractOSSAPolicy(ABC):
    def __init__(
        self,
        n: int,
        p: float,
        w: NDArray[np.float64],
        b: NDArray[np.int_],
        c: NDArray[np.int_]
    ) -> None:
        self.n = n
        self.p = p
        self.w = w
        self.b = b
        self.c = c

        # Initialize t = 0 and k_i^0 = b_i for all i
        self.t = 0
        self.k = self.b.copy()

        # Update cumulative supply and demand
        self.L = np.zeros(n, dtype=np.int_)
        self.D = np.zeros(n, dtype=np.int_)

    def receive_resupply(self, resupply: NDArray[np.int_]) -> None:
        assert np.all(resupply >= 0)
        self.L += resupply
        self.k += resupply
        self._handle_resupply(resupply)

    def act(self, demand: NDArray[np.int_]) -> NDArray[np.int_]:
        self.t += 1
        self.D += demand
        unmet_demand = np.maximum(0, demand - self.k)
        self.k = np.maximum(0, self.k - demand)
        return self._handle_demand(unmet_demand)

    # Allows certain subclasses to do post-processing of resupply
    def _handle_resupply(self, resupply: NDArray[np.int_]) -> None:
        pass

    @abstractmethod
    def _handle_demand(self, unmet_demand: NDArray[np.int_]) -> NDArray[np.int_]:
        raise NotImplementedError
