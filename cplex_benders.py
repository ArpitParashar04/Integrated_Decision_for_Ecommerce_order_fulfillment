"""Solve the order-fulfillment model with CPLEX's built-in (automatic) Benders.

Why this file exists
--------------------
benders_decomposition.py hand-codes the master/subproblem loop. CPLEX can do
the whole decomposition itself, and does it much better: it adds cuts inside a
single branch-and-bound tree (branch-and-Benders-cut), generates one cut per
independent subproblem (multi-cut), and strengthens the master internally.

What you give CPLEX
-------------------
The ORIGINAL compact formulation (exactly what optimization_engine_gurobi.py
builds), plus an annotation saying which variables are "master" (annotation 0)
and which belong to subproblems (annotation 1, 2, 3, ...). CPLEX moves every
constraint that touches a subproblem variable into that subproblem.

Pipeline
--------
1. Build the exact model with your existing Variables / Constraints / Objective
   classes in gurobipy (no changes to the model code).
2. Rename variables/constraints to short, solver-safe names (x0, x1, ... / r0,
   r1, ...) and export the model as MPS. Gurobi names such as
   "shipment_decision_binary[O1, P1, S1, ...]" contain brackets, commas and
   spaces, which CPLEX file readers do not accept reliably.
3. Read the MPS in CPLEX, attach the Benders annotation, set
   benders.strategy, and optimize.
4. Map the CPLEX solution back to the original index tuples and write the same
   Excel sheets your Gurobi / Benders runs write (so opt_post_processing works).

Usage
-----
    python cplex_benders.py --scenario S7_medium
    python cplex_benders.py --scenario S7_medium --mode full      # CPLEX decides the split
    python cplex_benders.py --scenario S7_medium --blocks single  # one big subproblem
    python cplex_benders.py --scenario S7_medium --skip-data-prep # reuse inputdata.json
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import gurobipy as gp

try:
    import cplex
    from cplex.exceptions import CplexError
except ImportError as exc:  # pragma: no cover - environment problem
    raise SystemExit(
        "The 'cplex' Python module is not installed. Install it with "
        "'pip install cplex' (limited to 1000 variables/constraints) or, for "
        "real instances, install CPLEX Studio / the academic edition and run "
        "'python <CPLEX_STUDIO_DIR>/python/setup.py install'."
    ) from exc

from Utilities import GetFileDirectory, setlogger
from optimization_engine_gurobi import (
    Constraints,
    InitializeSolver,
    ModelData,
    Objective,
    Variables,
)
from benders_decomposition import _write_results, load_model_data


# --------------------------------------------------------------------------
# 1. Build the exact (compact) model with the existing classes
# --------------------------------------------------------------------------
def build_exact_model(data: ModelData) -> Tuple[gp.Model, Variables]:
    """Build the full MIP exactly as optimization_engine_gurobi.Model does."""
    solver = InitializeSolver()
    variables = Variables(solver, data)
    Constraints(solver, data, variables)
    Objective(solver, data, variables)  # NB: this also writes model.lp
    solver.update()
    return solver, variables


# --------------------------------------------------------------------------
# 2. Decide which variables are master and which are subproblem
# --------------------------------------------------------------------------
# MASTER (annotation 0): everything integer/binary -> CPLEX keeps these in the
#   master MIP.
#       partition_selection_binary, shipment_decision_binary,
#       carton_selection_binary, transshipment_quantity (integer),
#       transshipment_decision_binary, transshipment_fixed_cost_indicator
# SUBPROBLEM (annotation >= 1): all continuous recourse variables. CPLEX
#   requires the subproblem to be an LP, and this set is.
#       inventory_balance, inventory_shortage, item_leadtime, item_lateness,
#       excess_lateness, split_count
#
# Independent blocks (checked against every constraint in Constraints):
#   Inventory_Shortage / Remaining_Inventory -> only inventory_*[w, i]
#   Direct/Transshipment leadtime            -> only item_leadtime[o, i]
#   Item_Lateness                            -> item_lateness[o,i], item_leadtime[o,i]
#   Item_Excess_Lateness                     -> excess_lateness[o,i], item_lateness[o,i]
#   Split_Count_Tracking                     -> only split_count[o]
# so the blocks are  {balance[w,i], shortage[w,i]},  {leadtime, lateness,
# excess}[o,i]  and  {split_count[o]}.  No constraint mixes two blocks, which
# is what CPLEX needs to treat them as separate subproblems (one cut each).
def build_subproblem_blocks(
    variables: Variables, mode: str
) -> Dict[int, int]:
    """Return {gurobi var index: annotation value} for subproblem variables."""
    blocks: Dict[int, int] = {}
    if mode == "single":
        groups = (
            variables.inventory_balance,
            variables.inventory_shortage,
            variables.item_leadtime,
            variables.item_lateness,
            variables.excess_lateness,
            variables.split_count,
        )
        for group in groups:
            for var in group.values():
                blocks[var.index] = 1
        return blocks

    # multi: one subproblem per (warehouse,item), per (order,item), per order
    next_id = 1
    for key in variables.inventory_balance:  # same key set as inventory_shortage
        blocks[variables.inventory_balance[key].index] = next_id
        blocks[variables.inventory_shortage[key].index] = next_id
        next_id += 1
    for key in variables.item_leadtime:  # same key set as lateness / excess
        blocks[variables.item_leadtime[key].index] = next_id
        blocks[variables.item_lateness[key].index] = next_id
        blocks[variables.excess_lateness[key].index] = next_id
        next_id += 1
    for key in variables.split_count:
        blocks[variables.split_count[key].index] = next_id
        next_id += 1
    return blocks


# --------------------------------------------------------------------------
# 3. Export to MPS with safe names
# --------------------------------------------------------------------------
def export_model(solver: gp.Model, path: str) -> int:
    """Rename everything to safe names and write an MPS. Returns #vars."""
    gvars = solver.getVars()
    solver.setAttr("VarName", gvars, ["x%d" % i for i in range(len(gvars))])
    constrs = solver.getConstrs()
    solver.setAttr("ConstrName", constrs, ["r%d" % i for i in range(len(constrs))])
    solver.update()
    solver.write(path)
    return len(gvars)


# --------------------------------------------------------------------------
# 4. CPLEX: annotate + solve
# --------------------------------------------------------------------------
def solve_in_cplex(
    mps_path: str,
    blocks: Dict[int, int],
    mode: str,
    time_limit: float,
    mip_gap: float,
    threads: int | None,
    seed: int | None,
    ann_path: str | None,
) -> Tuple["cplex.Cplex", Dict[int, float]]:
    cpx = cplex.Cplex()
    cpx.read(mps_path)

    names = cpx.variables.get_names()
    cpx_index = {name: i for i, name in enumerate(names)}

    strategy = cpx.parameters.benders.strategy.values
    if mode in ("user", "workers"):
        la = cpx.long_annotations
        anno = la.add(la.benders_annotation, la.benders_mastervalue)  # default = master (0)
        pairs = [(cpx_index["x%d" % gidx], val) for gidx, val in blocks.items()]
        la.set_values(anno, la.object_type.variable, pairs)
        cpx.parameters.benders.strategy.set(
            strategy.user if mode == "user" else strategy.workers
        )
        if ann_path:
            cpx.write_benders_annotation(ann_path)
    elif mode == "full":
        cpx.parameters.benders.strategy.set(strategy.full)
    else:
        raise ValueError("mode must be one of: user, full, workers")

    cpx.parameters.timelimit.set(time_limit)
    cpx.parameters.clocktype.set(2)  # wall-clock time
    cpx.parameters.mip.tolerances.mipgap.set(mip_gap)
    if threads:
        cpx.parameters.threads.set(threads)
    if seed is not None:
        cpx.parameters.randomseed.set(seed)

    t0 = time.perf_counter()
    cpx.solve()
    print("PHASE cplex_solve_seconds: %.3f" % (time.perf_counter() - t0))

    values: Dict[int, float] = {}
    if cpx.solution.is_primal_feasible():
        for name, val in zip(names, cpx.solution.get_values()):
            values[int(name[1:])] = val
    return cpx, values


# --------------------------------------------------------------------------
# 5. Map the solution back to your index tuples and write Excel
# --------------------------------------------------------------------------
GROUPS = {
    "partition": "partition_selection_binary",
    "shipment": "shipment_decision_binary",
    "carton": "carton_selection_binary",
    "transshipment_quantity": "transshipment_quantity",
    "transshipment_decision": "transshipment_decision_binary",
    "transshipment_fixed": "transshipment_fixed_cost_indicator",
    "inventory_balance": "inventory_balance",
    "inventory_shortage": "inventory_shortage",
    "split_count": "split_count",
    "item_leadtime": "item_leadtime",
    "item_lateness": "item_lateness",
    "excess_lateness": "excess_lateness",
}
MASTER_GROUPS = (
    "partition", "shipment", "carton",
    "transshipment_quantity", "transshipment_decision", "transshipment_fixed",
)


def capture_layout(variables: Variables) -> Dict[str, Dict]:
    """{group: {index-tuple: variable index}}. Must run BEFORE the Gurobi model
    is disposed, because Var.index becomes invalid afterwards."""
    return {
        group: {key: var.index for key, var in getattr(variables, attr).items()}
        for group, attr in GROUPS.items()
    }


def collect_solution(layout: Dict[str, Dict], values: Dict[int, float]):
    def pick(group: str) -> dict:
        integral = group in MASTER_GROUPS
        return {
            key: (round(values[idx]) if integral else values[idx])
            for key, idx in layout[group].items()
        }

    solution = {g: pick(g) for g in MASTER_GROUPS}
    subproblem = {g: pick(g) for g in GROUPS if g not in MASTER_GROUPS}
    return solution, subproblem


def solve_cplex_benders(
    data: ModelData,
    output_file: str,
    mode: str = "user",
    block_mode: str = "multi",
    time_limit: float | None = None,
    mip_gap: float | None = None,
    threads: int | None = None,
    seed: int | None = None,
    workdir: str = ".",
    keep_files: bool = False,
    write_ann: bool = False,
) -> dict:
    logger = logging.getLogger("RetailFulfillment")
    time_limit = time_limit or float(
        os.environ.get("FULFILLMENT_TIMELIMIT", "") or 2 * 60 * 60
    )
    mip_gap = mip_gap if mip_gap is not None else float(
        os.environ.get("FULFILLMENT_MIPGAP", "") or 0.001
    )
    if threads is None and os.environ.get("FULFILLMENT_THREADS"):
        threads = int(os.environ["FULFILLMENT_THREADS"])
    if seed is None and os.environ.get("FULFILLMENT_SEED"):
        seed = int(os.environ["FULFILLMENT_SEED"])

    t0 = time.perf_counter()
    solver, variables = build_exact_model(data)
    blocks = build_subproblem_blocks(variables, block_mode) if mode in ("user", "workers") else {}
    print("PHASE build_seconds: %.3f" % (time.perf_counter() - t0))
    print(
        "Model: %d vars, %d constraints | master vars: %d | subproblem vars: %d "
        "in %d block(s)"
        % (
            solver.NumVars,
            solver.NumConstrs,
            solver.NumVars - len(blocks),
            len(blocks),
            len(set(blocks.values())),
        )
    )

    Path(workdir).mkdir(parents=True, exist_ok=True)
    mps_path = str(Path(workdir) / "fulfillment_exact.mps")
    ann_path = str(Path(workdir) / "fulfillment.ann") if write_ann else None

    t1 = time.perf_counter()
    export_model(solver, mps_path)
    print("PHASE export_seconds: %.3f" % (time.perf_counter() - t1))
    layout = capture_layout(variables)  # indices, before the model is freed
    solver.dispose()  # free Gurobi memory before CPLEX starts

    cpx, values = solve_in_cplex(
        mps_path, blocks, mode, time_limit, mip_gap, threads, seed, ann_path
    )

    status = cpx.solution.get_status()
    status_str = cpx.solution.get_status_string()
    result = {"status": status, "status_string": status_str}
    print("CPLEX status: %d (%s)" % (status, status_str))

    if not values:
        print("CPLEX returned no feasible solution; no Excel written.")
        result["objective"] = None
        return result

    objective = cpx.solution.get_objective_value()
    best_bound = cpx.solution.MIP.get_best_objective()
    gap = cpx.solution.MIP.get_mip_relative_gap()
    result.update(objective=objective, best_bound=best_bound, mip_gap=gap)
    print(
        "Objective = %.6f | best bound = %.6f | relative gap = %.6g"
        % (objective, best_bound, gap)
    )
    logger.info(
        "CPLEX Benders: status=%s obj=%.6f bound=%.6f gap=%.6g",
        status_str, objective, best_bound, gap,
    )

    solution, subproblem = collect_solution(layout, values)
    result_path = _write_results(data, solution, subproblem, output_file)
    result["output_file"] = str(result_path)
    print(f"Results written to: {result_path}")

    if not keep_files and os.path.exists(mps_path):
        os.remove(mps_path)
    return result


# --------------------------------------------------------------------------
# CLI (same data pipeline as benders_decomposition.run)
# --------------------------------------------------------------------------
def run(args) -> dict:
    from main import update_model_settings
    from optimization_engine_gurobi import RunPlanningEngine
    from Utilities import readjson

    start = time.perf_counter()
    os.chdir(GetFileDirectory())
    logger = setlogger(scenario=args.scenario)
    if args.scenario:
        update_model_settings(args.scenario)

    pipeline = RunPlanningEngine(args.scenario or 20)
    if not args.skip_data_prep:
        pipeline.readdata()
        pipeline.validatedata()
        pipeline.writeinputjson()

    data = load_model_data(pipeline.modelsettings["inputjson"])
    logger.info("Starting CPLEX automatic Benders.")
    t_opt = time.perf_counter()
    result = solve_cplex_benders(
        data,
        pipeline.modelsettings["outputexcel"],
        mode=args.mode,
        block_mode=args.blocks,
        time_limit=args.time_limit,
        mip_gap=args.mip_gap,
        threads=args.threads,
        seed=args.seed,
        workdir=args.workdir,
        keep_files=args.keep_files,
        write_ann=args.write_ann,
    )
    print("PHASE optimisation_seconds: %.3f" % (time.perf_counter() - t_opt))

    if result.get("objective") is not None and not args.no_report:
        from opt_post_processing import generate_cost_report

        generate_cost_report()

    total = time.perf_counter() - start
    logger.info("Run time (seconds): %.2f", total)
    print("Run time (seconds): %.2f" % total)
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Order fulfillment with CPLEX automatic Benders decomposition."
    )
    p.add_argument("--scenario", default=None, help="Scenario folder, e.g. S7_medium.")
    p.add_argument(
        "--mode",
        choices=["user", "full", "workers"],
        default="user",
        help="user = use our master/sub annotation (recommended); "
        "full = CPLEX decomposes the model itself; "
        "workers = our annotation, plus Benders workers that solve the "
        "master's LP relaxation in parallel.",
    )
    p.add_argument(
        "--blocks",
        choices=["multi", "single"],
        default="multi",
        help="multi = one subproblem per (wh,item)/(order,item)/order -> one "
        "cut each (stronger); single = all recourse in one subproblem.",
    )
    p.add_argument("--time-limit", type=float, default=None, help="Seconds (default 7200).")
    p.add_argument("--mip-gap", type=float, default=None, help="Relative gap (default 0.001).")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--workdir", default="cplex_work", help="Where the MPS/ANN files go.")
    p.add_argument("--keep-files", action="store_true", help="Keep the exported MPS.")
    p.add_argument("--write-ann", action="store_true", help="Also write the .ann annotation file.")
    p.add_argument("--skip-data-prep", action="store_true", help="Reuse existing inputdata.json.")
    p.add_argument("--no-report", action="store_true", help="Skip opt_post_processing.")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
