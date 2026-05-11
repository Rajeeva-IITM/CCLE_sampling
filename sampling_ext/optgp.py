"""Provide a FastOptGPSampler with parallel FVA warmup."""

import logging
import pickle
from typing import TYPE_CHECKING, Optional

import numpy as np
from optlang.interface import OPTIMAL
from optlang.symbolics import Zero
from rich.progress import Progress

from cobra.core.configuration import Configuration
from cobra.sampling.hr_sampler import HRSampler, shared_np_array
from cobra.sampling.optgp import OptGPSampler
from cobra.util import ProcessPool


if TYPE_CHECKING:
    from cobra import Model


logger = logging.getLogger(__name__)

configuration = Configuration()


def _init_fva_worker(model_bytes: bytes, fwd_idx, rev_idx, bounds_tol) -> None:
    """Initialize a warmup worker with its own model copy."""
    global _w_model, _w_fwd_idx, _w_rev_idx, _w_bounds_tol
    # Configure the default Gurobi environment BEFORE any model is created.
    # gurobipy.read() (called during unpickling) implicitly creates the
    # default env; setting Threads first ensures the env starts with Threads=1.
    try:
        import gurobipy
        gurobipy.setParam("Threads", 1)
    except ImportError:
        pass
    _w_model = pickle.loads(model_bytes)
    _w_model.objective = Zero
    _w_fwd_idx = fwd_idx
    _w_rev_idx = rev_idx
    _w_bounds_tol = bounds_tol


def _solve_fva_single(args):
    """Solve one LP for a single reaction and sense.

    Parameters
    ----------
    args : tuple
        (reaction_index, sense) where sense is "min" or "max".

    Returns
    -------
    list or None
        Full primal solution vector, or None if skipped/infeasible.

    """
    i, sense = args
    model = _w_model

    r = model.reactions[i]
    if r.upper_bound - r.lower_bound < _w_bounds_tol:
        return None

    fwd_var = model.variables[_w_fwd_idx[i]]
    rev_var = model.variables[_w_rev_idx[i]]

    model.objective_direction = sense
    model.objective.set_linear_coefficients({fwd_var: 1, rev_var: -1})
    model.slim_optimize()

    result = None
    if model.solver.status == OPTIMAL:
        primals = model.solver.primal_values
        result = [primals[v.name] for v in model.variables]

    model.objective.set_linear_coefficients({fwd_var: 0, rev_var: 0})
    return result


class FastOptGPSampler(OptGPSampler):
    """OptGPSampler with parallel FVA warmup generation.

    Identical to :class:`cobra.sampling.OptGPSampler` except that the
    warmup phase (FVA over all reactions) is parallelized across the
    requested number of processes.

    Parameters
    ----------
    model : cobra.Model
        The cobra model from which to generate samples.
    thinning : int, optional
        Thinning factor for the sampling chain (default 100).
    processes : int, optional
        Number of processes for both warmup and sampling
        (default ``cobra.Configuration.processes``).
    nproj : int > 0, optional
        Re-projection frequency (default None).
    seed : int > 0, optional
        Random number seed (default None).
    progress : rich.progress.Progress, optional
        A rich Progress instance to add a warmup task to. When provided,
        an "FVA warmup" task is displayed alongside any existing tasks
        (default None).

    """

    def __init__(
        self,
        model: "Model",
        thinning: int = 100,
        processes: Optional[int] = None,
        nproj: Optional[int] = None,
        seed: Optional[int] = None,
        progress: Optional[Progress] = None,
        **kwargs,
    ) -> None:
        """Initialize a new FastOptGPSampler."""
        if processes is None:
            self.processes = configuration.processes
        else:
            self.processes = processes

        self._progress = progress

        # Call HRSampler.__init__ directly — this builds the problem matrices
        # and sets up fwd_idx/rev_idx but does NOT generate warmup points.
        HRSampler.__init__(self, model, thinning, nproj=nproj, seed=seed, **kwargs)

        # Generate warmup: parallel when possible, sequential fallback
        if self.processes > 1:
            self._parallel_fva_warmup()
        else:
            self.generate_fva_warmup()

        self.center = shared_np_array(
            (len(self.model.variables),), self.warmup.mean(axis=0)
        )

    def _parallel_fva_warmup(self) -> None:
        """Generate FVA warmup points in parallel across processes."""
        n_reactions = len(self.model.reactions)
        n_vars = len(self.model.variables)

        # Build individual tasks: (reaction_index, sense) for each reaction x direction
        tasks = [(i, "min") for i in range(n_reactions)] + [
            (i, "max") for i in range(n_reactions)
        ]
        total_tasks = len(tasks)

        # Tune chunksize: enough to amortize IPC, small enough for progress updates
        chunksize = max(1, min(50, n_reactions // (self.processes * 4)))

        all_solutions = []

        model_bytes = pickle.dumps(self.model)

        with ProcessPool(
            self.processes,
            initializer=_init_fva_worker,
            initargs=(model_bytes, self.fwd_idx, self.rev_idx, self.bounds_tol),
        ) as pool:
            results_iter = pool.imap_unordered(
                _solve_fva_single, tasks, chunksize=chunksize
            )

            if self._progress is not None:
                task_id = self._progress.add_task(
                    "FVA warmup", total=total_tasks
                )
                for result in results_iter:
                    if result is not None:
                        all_solutions.append(result)
                    self._progress.advance(task_id)
                self._progress.remove_task(task_id)
            else:
                for result in results_iter:
                    if result is not None:
                        all_solutions.append(result)

        self.n_warmup = len(all_solutions)

        if self.n_warmup == 0:
            raise ValueError("Flux cone only consists of a single point.")

        self.warmup = np.zeros((self.n_warmup, n_vars))
        for i, sol in enumerate(all_solutions):
            self.warmup[i, :] = sol

        # Remove redundant search directions
        keep = np.logical_not(self._is_redundant(self.warmup))
        self.warmup = self.warmup[keep, :]
        self.n_warmup = self.warmup.shape[0]

        # Handle edge cases (same logic as upstream)
        if len(self.warmup.shape) == 1 or self.warmup.shape[0] == 1:
            raise ValueError("Flux cone only consists of a single point.")
        elif self.n_warmup == 2:
            if not self.problem.homogeneous:
                raise ValueError(
                    "Cannot sample from an inhomogeneous problem "
                    "with only 2 search directions."
                )
            logger.info("All search directions on a line, adding another one.")
            newdir = self.warmup.T.dot([0.25, 0.25])
            self.warmup = np.vstack([self.warmup, newdir])
            self.n_warmup += 1

        # Store warmup in shared memory
        self.warmup = shared_np_array(
            (self.n_warmup, n_vars), self.warmup
        )

    def __getstate__(self):
        """Return the object for serialization."""
        d = super().__getstate__()
        d.pop("_progress", None)
        return d
