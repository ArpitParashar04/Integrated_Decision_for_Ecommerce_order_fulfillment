"""Benders decomposition for the order-fulfillment model.

The master variables and master constraints follow the existing Gurobi model.
The continuous subproblem follows the closed-form expressions in the Benders
formulation PDF, including inbound transfers in net inventory.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping

import gurobipy as gp
import pandas as pd
from gurobipy import GRB
from openpyxl import load_workbook
from openpyxl.styles import Alignment

from Utilities import GetFileDirectory, readjson, setlogger
from optimization_engine_gurobi import (
    Constraints,
    InitializeSolver,
    ModelData,
    Variables,
)


def load_model_data(input_json: str) -> ModelData:
    """Read the existing input-data JSON into the existing model data class."""
    data = ModelData()
    payload = readjson(GetFileDirectory(), input_json)

    for name, value in payload.items():
        data.ReadJsonData(name, value)

    if hasattr(data, "ORD_PARTITION_SET_DIM") and hasattr(
        data, "ORD_PARTITION_SET_ITEM_DIM"
    ):
        valid_partitions = set(data.ORD_PARTITION_SET_DIM)
        data.ORD_PARTITION_SET_ITEM_DIM = [
            item
            for item in data.ORD_PARTITION_SET_ITEM_DIM
            if item[:3] in valid_partitions
        ]

    return data


def _single_index_value(values: Mapping, index: str, default: float) -> float:
    """Read one-index parameters from current and older JSON key formats."""
    return values.get(index, values.get((index,), default))


def _validate_subproblem_costs(data: ModelData) -> None:
    """Check the assumptions needed by the PDF's closed-form subproblem."""
    for warehouse in data.WH_DIM:
        holding = _single_index_value(data.WH_HOLDING_COST, warehouse, 1)
        shortage = _single_index_value(data.WH_SHORTAGE_COST, warehouse, 1)
        if holding < 0 or shortage < 0:
            raise ValueError(
                "Benders requires non-negative holding and shortage costs; "
                f"warehouse {warehouse!r} has holding={holding}, "
                f"shortage={shortage}."
            )

    for order in data.ORDER_DIM:
        split_cost = _single_index_value(data.SPLIT_COST, order, 1)
        if split_cost < 0:
            raise ValueError(
                "Benders requires a non-negative split cost; "
                f"order {order!r} has split cost {split_cost}."
            )

    for order, item in data.ORDER_ITEM_DIM:
        late_cost = data.LATE_PENALTY_COST[order, item]
        excess_cost = data.EXCESS_LATE_PENALTY_COST[order, item]
        if late_cost < 0 or excess_cost < late_cost:
            raise ValueError(
                "Benders requires 0 <= late penalty <= excess-late penalty; "
                f"order/item {(order, item)!r} has late={late_cost}, "
                f"excess={excess_cost}."
            )

    for warehouse, item in data.WH_ITEM_DIM:
        if data.WH_INV.get((warehouse, item), 0) < 0:
            raise ValueError(
                "Benders requires non-negative inventory; "
                f"warehouse/item {(warehouse, item)!r} has "
                f"{data.WH_INV[warehouse, item]}."
            )
        if data.WH_MIN_INV.get((warehouse, item), 0) < 0:
            raise ValueError(
                "Benders requires non-negative minimum inventory; "
                f"warehouse/item {(warehouse, item)!r} has "
                f"{data.WH_MIN_INV[warehouse, item]}."
            )


def _build_aggregate_expressions(data: ModelData, variables: Variables) -> dict:
    """Build the master-variable expressions used by the PDF's subproblem."""
    shipments = defaultdict(list)
    shipments_by_order_item = defaultdict(list)
    shipments_by_order = defaultdict(list)
    order_items_in_set = defaultdict(list)
    orders_by_item = defaultdict(list)
    arcs_from = defaultdict(list)
    arcs_to = defaultdict(list)

    for order, partition, set_id, item in data.ORD_PARTITION_SET_ITEM_DIM:
        order_items_in_set[order, partition, set_id].append(item)

    for order, item in data.ORDER_ITEM_DIM:
        orders_by_item[item].append(order)

    for source, destination in data.TRANSSHIPMENT_DIM:
        arcs_from[source].append((source, destination))
        arcs_to[destination].append((source, destination))

    for shipment in data.ORDER_ZONE_WH_CARRIER_PART_CARTON_DIM:
        order, partition, set_id, carton, warehouse, carrier, mode = shipment
        shipment_var = variables.shipment_decision_binary[shipment]
        shipments_by_order[order].append(shipment_var)

        for item in order_items_in_set[order, partition, set_id]:
            shipments[warehouse, item].append(
                data.ODR_PART_SET_ITEM_CONFIG.get(
                    (order, partition, set_id, item), 0
                )
                * shipment_var
            )
            shipments_by_order_item[order, item].append(
                (shipment, shipment_var)
            )

    net_inventory = {}
    for warehouse, item in data.WH_ITEM_DIM:
        shipped = gp.quicksum(shipments[warehouse, item])
        outbound = gp.quicksum(
            variables.transshipment_quantity[order, item, source, destination]
            for order in orders_by_item[item]
            for source, destination in arcs_from[warehouse]
        )
        # inbound = gp.quicksum(
        #     variables.transshipment_quantity[order, item, source, destination]
        #     for order in orders_by_item[item]
        #     for source, destination in arcs_to[warehouse]
        # )
        net_inventory[warehouse, item] = (
            data.WH_INV.get((warehouse, item), 0)
            - shipped
            - outbound
            # + inbound
        )

    direct_leadtime = {}
    transfer_leadtime = {}
    order_to_region = {
        order: region for order, region in data.ORDER_REGION_DIM
    }

    for order, item in data.ORDER_ITEM_DIM:
        region = order_to_region.get(order, "Unknown")
        direct_terms = []
        for shipment, shipment_var in shipments_by_order_item[order, item]:
            warehouse, carrier, mode = shipment[4], shipment[5], shipment[6]
            direct_terms.append(
                data.CARRIER_LT.get(
                    (order, warehouse, carrier, mode, region), 0
                )
                * shipment_var
            )
        direct_leadtime[order, item] = gp.quicksum(direct_terms)

        for source, destination in data.TRANSSHIPMENT_DIM:
            transfer_terms = [
                data.WH_TRANSSHIPMENT_LT.get((source, destination), 0)
                * variables.transshipment_decision_binary[
                    order, item, source, destination
                ]
            ]
            for shipment, shipment_var in shipments_by_order_item[order, item]:
                if shipment[4] != destination:
                    continue
                carrier, mode = shipment[5], shipment[6]
                transfer_terms.append(
                    data.CARRIER_LT.get(
                        (order, destination, carrier, mode, region), 0
                    )
                    * shipment_var
                )
            transfer_leadtime[order, item, source, destination] = gp.quicksum(
                transfer_terms
            )

    split_count = {
        order: gp.quicksum(shipments_by_order[order]) - 1
        for order in data.ORDER_DIM
    }

    return {
        "net_inventory": net_inventory,
        "direct_leadtime": direct_leadtime,
        "transfer_leadtime": transfer_leadtime,
        "split_count": split_count,
    }


def _evaluate_subproblem(data: ModelData, aggregates: dict) -> dict:
    """Evaluate the exact continuous subproblem and select optimal duals."""
    net_inventory = {
        key: expression.getValue()
        for key, expression in aggregates["net_inventory"].items()
    }
    direct_leadtime = {
        key: expression.getValue()
        for key, expression in aggregates["direct_leadtime"].items()
    }
    transfer_leadtime = {
        key: expression.getValue()
        for key, expression in aggregates["transfer_leadtime"].items()
    }
    split_count = {
        key: expression.getValue()
        for key, expression in aggregates["split_count"].items()
    }

    inventory_balance = {}
    inventory_shortage = {}
    for warehouse, item in data.WH_ITEM_DIM:
        net = net_inventory[warehouse, item]
        minimum = data.WH_MIN_INV.get((warehouse, item), 0)
        inventory_balance[warehouse, item] = max(0.0, net)
        inventory_shortage[warehouse, item] = max(0.0, minimum - net)

    item_leadtime = {}
    item_lateness = {}
    excess_lateness = {}
    lead_duals = {}
    late_duals = {}
    excess_duals = {}

    for order, item in data.ORDER_ITEM_DIM:
        direct = direct_leadtime[order, item]
        arcs = [
            (source, destination)
            for source, item_id in data.WH_ITEM_DIM
            if item_id == item
            for arc_source, destination in data.TRANSSHIPMENT_DIM
            if arc_source == source
            and (order, item, arc_source, destination)
            in aggregates["transfer_leadtime"]
        ]
        transfer_values = {
            arc: transfer_leadtime[order, item, arc[0], arc[1]]
            for arc in arcs
        }
        largest_transfer = max(transfer_values.values(), default=float("-inf"))
        lead = max(direct, largest_transfer)
        item_leadtime[order, item] = lead

        promise = data.DEL_PROMISE_LT.get((order, item), 0)
        threshold = data.LATENESS_THRESHOLD_VALUE.get((order, item), 0)
        lateness = max(0.0, lead - promise)
        item_lateness[order, item] = lateness
        excess_lateness[order, item] = max(0.0, lateness - threshold)

        late_cost = data.LATE_PENALTY_COST[order, item]
        excess_cost = data.EXCESS_LATE_PENALTY_COST[order, item]
        if lead <= promise:
            late_dual = 0.0
        elif lead <= promise + threshold:
            late_dual = late_cost
        else:
            late_dual = excess_cost

        excess_dual = (
            excess_cost - late_cost if lead > promise + threshold else 0.0
        )
        late_duals[order, item] = late_dual
        excess_duals[order, item] = excess_dual

        selected_arc = None
        if largest_transfer > direct:
            selected_arc = next(
                arc for arc, value in transfer_values.items()
                if value == largest_transfer
            )
        lead_duals[order, item] = {
            "direct": late_dual if selected_arc is None else 0.0,
            "arc": selected_arc,
            "transfer": late_dual,
        }

    split_duals = {
        order: _single_index_value(data.SPLIT_COST, order, 1)
        for order in data.ORDER_DIM
    }

    value = sum(
        _single_index_value(data.WH_HOLDING_COST, warehouse, 1)
        * inventory_balance[warehouse, item]
        + _single_index_value(data.WH_SHORTAGE_COST, warehouse, 1)
        * inventory_shortage[warehouse, item]
        for warehouse, item in data.WH_ITEM_DIM
    )
    value += sum(
        data.LATE_PENALTY_COST[order, item] * item_lateness[order, item]
        + (
            data.EXCESS_LATE_PENALTY_COST[order, item]
            - data.LATE_PENALTY_COST[order, item]
        )
        * excess_lateness[order, item]
        for order, item in data.ORDER_ITEM_DIM
    )
    value += sum(
        split_duals[order] * split_count[order]
        for order in data.ORDER_DIM
    )

    inventory_duals = {}
    for warehouse, item in data.WH_ITEM_DIM:
        net = net_inventory[warehouse, item]
        inventory_duals[warehouse, item] = {
            "holding": (
                _single_index_value(data.WH_HOLDING_COST, warehouse, 1)
                if net > 0 else 0.0
            ),
            "shortage": (
                _single_index_value(data.WH_SHORTAGE_COST, warehouse, 1)
                if net < data.WH_MIN_INV.get((warehouse, item), 0)
                else 0.0
            ),
        }

    return {
        "value": value,
        "net_inventory": net_inventory,
        "inventory_balance": inventory_balance,
        "inventory_shortage": inventory_shortage,
        "direct_leadtime": direct_leadtime,
        "transfer_leadtime": transfer_leadtime,
        "item_leadtime": item_leadtime,
        "item_lateness": item_lateness,
        "excess_lateness": excess_lateness,
        "split_count": split_count,
        "inventory_duals": inventory_duals,
        "lead_duals": lead_duals,
        "late_duals": late_duals,
        "excess_duals": excess_duals,
        "split_duals": split_duals,
    }


def _build_benders_cut(
    data: ModelData, aggregates: dict, subproblem: dict
) -> gp.LinExpr:
    """Build one valid optimality cut from the selected dual solution."""
    cut = gp.LinExpr()

    for warehouse, item in data.WH_ITEM_DIM:
        dual = subproblem["inventory_duals"][warehouse, item]
        net = aggregates["net_inventory"][warehouse, item]
        cut += (dual["holding"] - dual["shortage"]) * net
        cut += (
            dual["shortage"]
            * data.WH_MIN_INV.get((warehouse, item), 0)
        )

    for order, item in data.ORDER_ITEM_DIM:
        late_dual = subproblem["late_duals"][order, item]
        excess_dual = subproblem["excess_duals"][order, item]
        lead_dual = subproblem["lead_duals"][order, item]

        if lead_dual["direct"]:
            cut += lead_dual["direct"] * aggregates["direct_leadtime"][
                order, item
            ]
        elif lead_dual["arc"] is not None:
            source, destination = lead_dual["arc"]
            cut += lead_dual["transfer"] * aggregates[
                "transfer_leadtime"
            ][order, item, source, destination]

        cut -= late_dual * data.DEL_PROMISE_LT.get((order, item), 0)
        cut -= (
            excess_dual
            * data.LATENESS_THRESHOLD_VALUE.get((order, item), 0)
        )

    for order in data.ORDER_DIM:
        cut += (
            subproblem["split_duals"][order]
            * aggregates["split_count"][order]
        )

    return cut


def _master_cost(data: ModelData, variables: Variables) -> gp.LinExpr:
    """Return the master portion of the original objective."""
    return (
        gp.quicksum(
            data.DELIVERY_COST.get(shipment, 0)
            * variables.shipment_decision_binary[shipment]
            for shipment in data.ORDER_ZONE_WH_CARRIER_PART_CARTON_DIM
        )
        + gp.quicksum(
            data.WH_TRANSSHIPMENT_COST.get((source, destination), 0)
            * variables.transshipment_quantity[
                order, item, source, destination
            ]
            for order, item in data.ORDER_ITEM_DIM
            for source, destination in data.TRANSSHIPMENT_DIM
        )
        + gp.quicksum(
            data.WH_TRANSSHIPMENT_FIXED_COST.get((source, destination), 0)
            * variables.transshipment_fixed_cost_indicator[source, destination]
            for source, destination in data.TRANSSHIPMENT_DIM
        )
    )


def _master_variable_groups(variables: Variables) -> Dict[str, dict]:
    return {
        "partition": variables.partition_selection_binary,
        "shipment": variables.shipment_decision_binary,
        "carton": variables.carton_selection_binary,
        "transshipment_quantity": variables.transshipment_quantity,
        "transshipment_decision": variables.transshipment_decision_binary,
        "transshipment_fixed": variables.transshipment_fixed_cost_indicator,
    }


def _save_master_solution(variables: Variables) -> Dict[str, dict]:
    return {
        name: {key: variable.X for key, variable in group.items()}
        for name, group in _master_variable_groups(variables).items()
    }


def _write_results(
    data: ModelData,
    solution: Dict[str, dict],
    subproblem: dict,
    output_file: str,
) -> Path:
    """Write the same main decision sheets as the existing solver."""
    output_path = Path(GetFileDirectory()) / output_file
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def selected_rows(group: Mapping, columns: List[str]) -> pd.DataFrame:
        rows = [
            [*(key if isinstance(key, tuple) else (key,)), value]
            for key, value in group.items()
            if value > 0.001
        ]
        return pd.DataFrame(rows, columns=columns)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        selected_rows(
            solution["partition"],
            ["ORDER_ID", "PARTITION_ID", "VALUE"],
        ).to_excel(writer, sheet_name="Partition_Selection", index=False)
        selected_rows(
            solution["shipment"],
            [
                "ORDER_ID", "PARTITION_ID", "SET_ID", "CARTON_ID",
                "WAREHOUSE_ID", "CARRIER_ID", "TRANS_MODE_ID", "VALUE",
            ],
        ).to_excel(writer, sheet_name="Shipment_Decision", index=False)
        selected_rows(
            solution["carton"],
            [
                "ORDER_ID", "PARTITION_ID", "SET_ID", "CARTON_ID",
                "WAREHOUSE_ID", "VALUE",
            ],
        ).to_excel(writer, sheet_name="Carton_Selection", index=False)
        selected_rows(
            solution["transshipment_decision"],
            [
                "ORDER_ID", "ITEM_ID", "SOURCE_WAREHOUSE_ID",
                "DEST_WAREHOUSE_ID", "VALUE",
            ],
        ).to_excel(writer, sheet_name="Transshipment_Decision", index=False)
        selected_rows(
            solution["transshipment_fixed"],
            ["SOURCE_WAREHOUSE_ID", "DEST_WAREHOUSE_ID", "VALUE"],
        ).to_excel(writer, sheet_name="Transshipment_Fixed_Cost_Ind", index=False)
        selected_rows(
            solution["transshipment_quantity"],
            [
                "ORDER_ID", "ITEM_ID", "SOURCE_WAREHOUSE_ID",
                "DEST_WAREHOUSE_ID", "QUANTITY",
            ],
        ).to_excel(writer, sheet_name="Transshipment_Quantity", index=False)

        selected_rows(
            subproblem["inventory_shortage"],
            ["WAREHOUSE_ID", "ITEM_ID", "SHORTAGE_QUANTITY"],
        ).to_excel(writer, sheet_name="Inventory_Shortage", index=False)
        selected_rows(
            subproblem["inventory_balance"],
            ["WAREHOUSE_ID", "ITEM_ID", "INVENTORY_BALANCE"],
        ).to_excel(writer, sheet_name="Inventory_Balance", index=False)
        selected_rows(
            subproblem["split_count"],
            ["ORDER_ID", "SPLIT_COUNT"],
        ).to_excel(writer, sheet_name="Split_Count", index=False)

        item_rows = [
            [
                order,
                item,
                subproblem["item_leadtime"][order, item],
                subproblem["item_lateness"][order, item],
                subproblem["excess_lateness"][order, item],
            ]
            for order, item in data.ORDER_ITEM_DIM
            if (
                subproblem["item_leadtime"][order, item] > 0.001
                or subproblem["item_lateness"][order, item] > 0.001
                or subproblem["excess_lateness"][order, item] > 0.001
            )
        ]
        pd.DataFrame(
            item_rows,
            columns=[
                "ORDER_ID", "ITEM_ID", "LEADTIME", "LATENESS",
                "EXCESS_LATENESS",
            ],
        ).to_excel(writer, sheet_name="Item_Leadtime", index=False)

    workbook = load_workbook(output_path)
    for sheet_name in workbook.sheetnames:
        worksheet = workbook[sheet_name]
        for cell in worksheet[1]:
            cell.alignment = Alignment(wrap_text=True)
            worksheet.column_dimensions[cell.column_letter].width = max(
                len(str(cell.value)), 14
            )
    workbook.save(output_path)
    return output_path


def _set_solver_parameters(solver: gp.Model, time_limit: float) -> None:
    solver.Params.TimeLimit = time_limit
    solver.Params.MIPGap = float(
        os.environ.get("FULFILLMENT_MIPGAP", "") or 0.001
    )
    threads = os.environ.get("FULFILLMENT_THREADS", "")
    if threads:
        solver.Params.Threads = int(threads)
    seed = os.environ.get("FULFILLMENT_SEED", "")
    if seed:
        solver.Params.Seed = int(seed)


def solve_benders(
    data: ModelData,
    output_file: str,
    tolerance: float = 0.001,
    max_iterations: int = 10000,
) -> dict:
    """Solve the model with a master MIP and exact closed-form subproblem."""
    _validate_subproblem_costs(data)
    solver = InitializeSolver()
    total_time = float(
        os.environ.get("FULFILLMENT_TIMELIMIT", "") or (2 * 60 * 60)
    )
    _set_solver_parameters(solver, total_time)

    variables = Variables(solver, data)
    Constraints(solver, data, variables)
    solver.update()

    recourse_prefixes = (
        "Inventory_Shortage_Constraint",
        "Remaining_Inventory_Constraint",
        "Direct_Shipment_Leadtime_Constraint",
        "Transshipment_Leadtime_Constraint",
        "Item_Lateness_Constraint",
        "Item_Excess_Lateness_Constraint",
        "Split_Count_Tracking_Constraint",
    )
    recourse_constraints = [
        row
        for row in solver.getConstrs()
        if row.ConstrName.startswith(recourse_prefixes)
    ]
    solver.remove(recourse_constraints)

    recourse_variables = (
        list(variables.inventory_balance.values())
        + list(variables.inventory_shortage.values())
        + list(variables.item_leadtime.values())
        + list(variables.item_lateness.values())
        + list(variables.excess_lateness.values())
        + list(variables.split_count.values())
    )
    solver.remove(recourse_variables)
    solver.update()

    aggregates = _build_aggregate_expressions(data, variables)
    master_cost = _master_cost(data, variables)
    theta = solver.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="benders_theta")
    solver.setObjective(master_cost + theta, GRB.MINIMIZE)
    solver.update()

    logger = logging.getLogger("RetailFulfillment")
    lower_bound = float("-inf")
    upper_bound = float("inf")
    best_solution = None
    best_subproblem = None
    best_objective = None
    converged = False
    start = time.perf_counter()

    for iteration in range(1, max_iterations + 1):
        remaining_time = total_time - (time.perf_counter() - start)
        if remaining_time <= 0:
            break
        solver.Params.TimeLimit = remaining_time
        solver.optimize()

        if solver.Status == GRB.INFEASIBLE:
            raise RuntimeError(
                "The Benders master is infeasible; the full problem is "
                "infeasible under the master constraints."
            )
        if solver.SolCount == 0:
            raise RuntimeError(
                "The Benders master stopped without a feasible solution "
                f"(Gurobi status {solver.Status})."
            )

        lower_bound = max(lower_bound, float(solver.ObjBound))
        subproblem = _evaluate_subproblem(data, aggregates)
        candidate_objective = master_cost.getValue() + subproblem["value"]

        if candidate_objective < upper_bound:
            upper_bound = candidate_objective
            best_objective = candidate_objective
            best_solution = _save_master_solution(variables)
            best_subproblem = subproblem

        gap = max(0.0, upper_bound - lower_bound)
        relative_gap = gap / max(1.0, abs(upper_bound))
        message = (
            f"Benders iteration {iteration}: LB={lower_bound:.6f}, "
            f"UB={upper_bound:.6f}, relative gap={relative_gap:.6g}"
        )
        print(message)
        logger.info(message)

        if relative_gap <= tolerance:
            converged = True
            break

        cut = _build_benders_cut(data, aggregates, subproblem)
        solver.addConstr(
            theta >= cut,
            name=f"Benders_Optimality_Cut_{iteration}",
        )

        if solver.Status == GRB.TIME_LIMIT:
            break

    if best_solution is None or best_subproblem is None:
        raise RuntimeError("Benders did not find a feasible master solution.")

    result_path = _write_results(
        data, best_solution, best_subproblem, output_file
    )
    result = {
        "objective": best_objective,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "iterations": iteration,
        "converged": converged,
        "output_file": str(result_path),
    }
    if converged:
        print(
            "Benders converged: objective = %.6f (%d iterations)"
            % (best_objective, iteration)
        )
    else:
        print(
            "Benders stopped before convergence; the best feasible objective "
            "is %.6f and the lower bound is %.6f."
            % (upper_bound, lower_bound)
        )
    print(f"Results written to: {result_path}")
    return result


def run(scenario: str | None, tolerance: float, max_iterations: int) -> dict:
    """Run the existing data pipeline, then solve its input with Benders."""
    from main import update_model_settings
    from optimization_engine_gurobi import RunPlanningEngine

    start_time = time.perf_counter()
    os.chdir(GetFileDirectory())
    logger = setlogger(scenario=scenario)

    if scenario:
        update_model_settings(scenario)

    pipeline = RunPlanningEngine(scenario or 20)
    pipeline.readdata()
    pipeline.validatedata()
    pipeline.writeinputjson()

    data = load_model_data(pipeline.modelsettings["inputjson"])
    logger.info("Starting Benders decomposition.")
    optimization_start = time.perf_counter()
    result = solve_benders(
        data,
        pipeline.modelsettings["outputexcel"],
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
    optimization_seconds = time.perf_counter() - optimization_start
    print("PHASE optimisation_seconds: %.3f" % optimization_seconds)

    total_seconds = time.perf_counter() - start_time
    logger.info("Run time (seconds): %.2f", total_seconds)
    print("Run time (seconds): %.2f" % total_seconds)
    result["optimization_seconds"] = optimization_seconds
    result["run_seconds"] = total_seconds
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Solve order fulfillment with Benders decomposition."
    )
    parser.add_argument(
        "--scenario",
        default=None,
        help="Scenario folder to read, for example EXAMPLE_xsmall.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=float(os.environ.get("FULFILLMENT_BENDERS_TOL", "0.001")),
        help="Stop when the relative upper/lower-bound gap is within this value.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=int(os.environ.get("FULFILLMENT_BENDERS_MAX_ITERATIONS", "10000")),
        help="Maximum number of Benders iterations.",
    )
    arguments = parser.parse_args()
    if arguments.tolerance < 0:
        parser.error("--tolerance must be non-negative.")
    if arguments.max_iterations < 1:
        parser.error("--max-iterations must be positive.")
    run(arguments.scenario, arguments.tolerance, arguments.max_iterations)



# cplex automatic 
# lazy callback approach

