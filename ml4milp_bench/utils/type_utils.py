import numpy as np
from enum import Enum
from typing import Union


def to_numpy(x: Union[np.ndarray, list]):
    if type(x) == list:
        return np.array(x)
    elif type(x) == np.ndarray:
        return x
    else:
        raise NotImplementedError()


# ---------------------------------------------------------------------------
# Problem / Task types
# ---------------------------------------------------------------------------

class TASK_TYPE(str, Enum):
    """
    Unified problem taxonomy.

    Three top-level categories mirror the folder structure:
      LP  -> pure linear programs (no integer variables)
      ILP -> pure integer programs (all variables integer)
      MILP -> mixed-integer programs (binary + continuous)

    ILP is further split into:
      binary     -> all integer variables are 0-1
      non-binary -> integer variables with general bounds
    """

    # ------------------------------------------------------------------
    # LP — Linear Programs  (dataset/LP/)
    # ------------------------------------------------------------------
    LP_RAND = "Random Synthetic LP (LP/Rand)"

    # ------------------------------------------------------------------
    # ILP / binary — Pure 0-1 Integer Programs  (dataset/ILP/binary/)
    # ------------------------------------------------------------------
    SC     = "Set Covering (SC)"                        # Gasse 2019, DiffILO
    CA     = "Combinatorial Auctions (CA)"              # Gasse 2019, FMIP
    MIS    = "Maximum Independent Set (MIS)"            # Gasse 2019, FMIP
    GIS    = "Generalized Independent Set (GIS)"        # FMIP, Colombi 2017
    MCUT   = "Maximum Cut (MCut)"                       # graph cut 0-1 ILP
    ILP_BINARY_RAND = "Random Synthetic Binary ILP (ILP/binary/Rand)"

    # ------------------------------------------------------------------
    # ILP / non-binary — General Integer Programs  (dataset/ILP/non-binary/)
    # ------------------------------------------------------------------
    IM     = "Integer Multicommodity Flow (IM)"         # non-binary ILP
    ILP_NONBINARY_RAND = "Random Synthetic Non-Binary ILP (ILP/non-binary/Rand)"

    # ------------------------------------------------------------------
    # MILP — Mixed-Integer Programs  (dataset/MILP/)
    # ------------------------------------------------------------------
    CFL       = "Capacitated Facility Location (CFL)"          # Gasse 2019, Cornuejols 1991
    FCMNF     = "Fixed-Charge Multi-Commodity Network Flow (FCMNF)"  # FMIP, Hewitt 2010
    WA        = "Workload Apportionment / Load Balancing (WA)"  # ML4CO 2021, FMIP LB
    BIP       = "Balanced Item Placement (BIP)"                 # ML4CO 2021
    ANONYMOUS = "Anonymous / Maritime Inventory Routing (Anonymous)"  # ML4CO 2021
    MIPLIB2017 = "MIPLIB 2017 Heterogeneous Benchmark (MIPLIB2017)"  # cross-distribution


# ---------------------------------------------------------------------------
# Variable-type taxonomy (mirrors dataset sub-folder names)
# ---------------------------------------------------------------------------

class VAR_TYPE(str, Enum):
    CONT         = "continuous"  # continuous only
    BINARY       = "binary"        # 0-1 integer only
    INT          = "non-binary integer"    # general integer (bounds != {0,1})
    MIXED        = "mixed"         # binary + continuous (MILP)


# Mapping: TASK_TYPE -> VAR_TYPE
TASK_VAR_TYPE: dict[TASK_TYPE, VAR_TYPE] = {
    TASK_TYPE.LP_RAND:             VAR_TYPE.CONT,
    TASK_TYPE.SC:                  VAR_TYPE.BINARY,
    TASK_TYPE.CA:                  VAR_TYPE.BINARY,
    TASK_TYPE.MIS:                 VAR_TYPE.BINARY,
    TASK_TYPE.GIS:                 VAR_TYPE.BINARY,
    TASK_TYPE.MCUT:                VAR_TYPE.BINARY,
    TASK_TYPE.ILP_BINARY_RAND:     VAR_TYPE.BINARY,
    TASK_TYPE.IM:                  VAR_TYPE.INT,
    TASK_TYPE.ILP_NONBINARY_RAND:  VAR_TYPE.INT,
    TASK_TYPE.CFL:                 VAR_TYPE.BINARY,
    TASK_TYPE.FCMNF:               VAR_TYPE.MIXED,
    TASK_TYPE.WA:                  VAR_TYPE.MIXED,
    TASK_TYPE.BIP:                 VAR_TYPE.MIXED,
    TASK_TYPE.ANONYMOUS:           VAR_TYPE.MIXED,
    TASK_TYPE.MIPLIB2017:          VAR_TYPE.MIXED,
}


# ---------------------------------------------------------------------------
# Solver types
# ---------------------------------------------------------------------------

class SOLVER_TYPE(str, Enum):
    GUROBI = "Gurobi"
    SCIP   = "SCIP"
    COPT   = "COPT"
    CPLEX  = "CPLEX"


# Mapping: TASK_TYPE -> supported solvers
TASK_SUPPORT_SOLVER: dict[TASK_TYPE, list[SOLVER_TYPE]] = {
    # All MILP/ILP tasks are supported by the four commercial/open solvers
    task: [SOLVER_TYPE.GUROBI, SOLVER_TYPE.SCIP, SOLVER_TYPE.COPT, SOLVER_TYPE.CPLEX]
    for task in TASK_TYPE
    if task != TASK_TYPE.LP_RAND
}
# LP tasks also supported by all solvers
TASK_SUPPORT_SOLVER[TASK_TYPE.LP_RAND] = [
    SOLVER_TYPE.GUROBI, SOLVER_TYPE.SCIP, SOLVER_TYPE.COPT, SOLVER_TYPE.CPLEX
]


# ---------------------------------------------------------------------------
# Dataset directory name -> TASK_TYPE  (for IO utilities)
# ---------------------------------------------------------------------------

DIRNAME_TO_TASK: dict[str, TASK_TYPE] = {
    # LP
    "Rand":        TASK_TYPE.LP_RAND,          # resolved by parent path at IO layer
    # ILP/binary
    "SC":          TASK_TYPE.SC,
    "CA":          TASK_TYPE.CA,
    "MIS":         TASK_TYPE.MIS,
    "GIS":         TASK_TYPE.GIS,
    "MCut":        TASK_TYPE.MCUT,
    # ILP/non-binary
    "IM":          TASK_TYPE.IM,
    # MILP
    "CFL":         TASK_TYPE.CFL,
    "FCMNF":       TASK_TYPE.FCMNF,
    "WA":          TASK_TYPE.WA,
    "BIP":         TASK_TYPE.BIP,
    "Anonymous":   TASK_TYPE.ANONYMOUS,
    "MIPLIB2017":  TASK_TYPE.MIPLIB2017,
}
