"""
Capacity of the controlled signal TL and the demand scaling of demand_version 4.

Signal-engineering lane-group method (Highway Capacity Manual, Webster): a lane discharges
SATURATION_FLOW vehicles per hour of green; its capacity is that times its green share; the degree
of saturation X of the intersection is the smallest total green share any timing of the program's
own phases needs for the demand, divided by the green left after lost time at MAX_CYCLE. A lane
is shared first-in first-out, so every movement with demand on it needs green for the lane's flow.

demand_version 4 scales a site's demand so that X <= TARGET_X and re-times TL's fixed-time program
for the scaled demand (equal degree of saturation RETIME_X per phase, Webster's split rule, the
shortest cycle in [MIN_CYCLE, MAX_CYCLE]). SATURATION_FLOW is what IntersectionZoo's human drivers
achieve in SUMO 1.25 (one lane with a standing queue; SUMO's default car gives 1,804), not the
real-world 1,800-1,900.
"""

import math
import re
from dataclasses import dataclass

import numpy as np

SATURATION_FLOW = 1338.0  # veh/h of green per lane, IntersectionZoo human drivers
RIGHT_ONLY_FACTOR = 0.85  # lane serving only right turns (HCM)
LEFT_ONLY_FACTOR = 0.95  # lane serving only left turns or U-turns (HCM, protected)
LANE_CAP = 0.5 * SATURATION_FLOW  # version 4 per-lane demand cap: a lane's capacity at 50 % green
STARTUP_LOST = 2.0  # s per green phase (HCM)
MAX_CYCLE = 120.0
MIN_CYCLE = 40.0
TARGET_X = 0.9  # practical capacity
RETIME_X = 0.85
MIN_GREEN = 5.0  # s of effective green per phase
TURN_CONE = 50.0  # degrees: |angle| above this is a turn


def turn_angle(net, approach: str, destination: str) -> float:
    """
    Signed turn angle in degrees from approach leg to destination leg through TL, from the node
    positions: negative turns right, positive turns left, 0 is straight on (U-turns are +-180).

    Args:
        net: sumolib network.
        approach: node id of the approach leg.
        destination: node id of the exit leg.

    Returns:
        The angle in degrees, in [-180, 180).
    """
    approach_x, approach_y = net.getNode(approach).getCoord()
    tl_x, tl_y = net.getNode("TL").getCoord()
    destination_x, destination_y = net.getNode(destination).getCoord()
    heading = math.atan2(tl_y - approach_y, tl_x - approach_x)
    turn = math.atan2(destination_y - tl_y, destination_x - tl_x) - heading
    return math.degrees((turn + math.pi) % (2 * math.pi) - math.pi)


def min_green_shares(served: np.ndarray, ratio: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Smallest sum of phase green shares g >= 0 with served @ g >= ratio (served[j, p] = 1 if
    constraint j has green in phase p, ratio[j] = flow / saturation flow).

    Solved exactly through its dual, max ratio @ y s.t. served.T @ y <= 1, y >= 0, with a dense
    simplex (Bland's rule): problems here have 2-8 phases and a few dozen constraints. The g of the
    covering problem are the dual prices of the packing constraints. Raises ValueError when a
    constraint with positive ratio has no green phase.

    Args:
        served: [constraints, phases] 0/1 matrix.
        ratio: [constraints] flow ratios.

    Returns:
        (sum of the green shares, green share of every phase).
    """
    num_constraints, num_phases = served.shape
    if num_constraints == 0:
        return 0.0, np.zeros(num_phases)
    if np.any((served.sum(axis=1) == 0) & (ratio > 0)):
        raise ValueError("a movement with demand has no green phase")
    # tableau: rows = phases (served.T y + s = 1), last row = objective (-ratio, 0)
    tableau = np.zeros((num_phases + 1, num_constraints + num_phases + 1))
    tableau[:num_phases, :num_constraints] = served.T
    tableau[:num_phases, num_constraints : num_constraints + num_phases] = np.eye(num_phases)
    tableau[:num_phases, -1] = 1.0
    tableau[-1, :num_constraints] = -ratio
    basis = list(range(num_constraints, num_constraints + num_phases))  # slack variables
    for _ in range(10_000):
        # Bland's rule: the first column with a negative reduced cost enters ...
        entering = next(
            (
                column
                for column in range(num_constraints + num_phases)
                if tableau[-1, column] < -1e-12
            ),
            None,
        )
        if entering is None:
            break
        pivot_column = tableau[:num_phases, entering]
        candidate_rows = [row for row in range(num_phases) if pivot_column[row] > 1e-12]
        if not candidate_rows:  # cannot happen with ratio >= 0 and served in {0, 1}
            raise ValueError("unbounded")
        # ... and the row with the smallest ratio test (ties: smallest basic variable) leaves
        leaving = min(
            candidate_rows, key=lambda row: (tableau[row, -1] / pivot_column[row], basis[row])
        )
        tableau[leaving] /= tableau[leaving, entering]
        for row in range(num_phases + 1):
            if row != leaving and tableau[row, entering] != 0:
                tableau[row] -= tableau[row, entering] * tableau[leaving]
        basis[leaving] = entering
    else:
        raise RuntimeError("simplex did not converge")
    # g: the dual prices of the packing constraints, in the slack columns of the objective row
    green_shares = np.clip(tableau[-1, num_constraints : num_constraints + num_phases], 0.0, None)
    return float(tableau[-1, -1]), green_shares


@dataclass
class SignalPlan:
    """X of TL for a demand, the factor that brings it to TARGET_X, and the re-timed program."""

    x: float  # degree of saturation of the given demand (best timing of the phases, MAX_CYCLE)
    scale: float  # demand factor, min(1, TARGET_X / x)
    lost: float  # lost time per cycle, s
    green_index: list[int]  # indices of the program's green phases
    green_shares: list[float]  # minimal green shares of the unscaled demand
    cycle: float  # re-timed cycle, s
    durations: list[float]  # re-timed phase durations, s (yellow and all-red unchanged)


def movement_kind(net, approach: str, destination: str) -> str:
    """
    Kind of the movement from an approach leg to an exit leg through TL, by its turn angle.

    Args:
        net: sumolib network.
        approach: node id of the approach leg.
        destination: node id of the exit leg.

    Returns:
        "left" (U-turns included), "right" or "straight".
    """
    if approach == destination:
        return "left"
    angle = turn_angle(net, approach, destination)
    return "right" if angle < -TURN_CONE else "left" if angle > TURN_CONE else "straight"


def signal_plan(net, flows: dict[tuple[str, str], float]) -> SignalPlan:
    """
    Plan for TL of a sumolib net read with programs, for movement flows {(approach, exit): veh/h}.

    Args:
        net: sumolib network read with withPrograms=True.
        flows: vehicles per hour of every (approach leg, exit leg).

    Returns:
        The SignalPlan: degree of saturation, demand factor and the re-timed program.
    """
    tls = net.getTLS("TL")
    phases = list(tls.getPrograms().values())[0].getPhases()
    green_index = [
        phase_index
        for phase_index, phase in enumerate(phases)
        if any(signal in "Gg" for signal in phase.state)
    ]
    # yellow / all-red phases and the start-up loss of every green phase
    lost = sum(
        phase.duration
        for phase_index, phase in enumerate(phases)
        if phase_index not in green_index
    )
    lost += STARTUP_LOST * len(green_index)
    # incoming lane id -> its approach, the exits it serves and its link indices
    lanes: dict[str, dict] = {}
    link_destination: dict[int, str] = {}
    for link_index, links in sorted(tls.getLinks().items()):
        for in_lane, out_lane, _via in links:
            approach = in_lane.getEdge().getID().split("2TL")[0]  # A2TL or A2TL_intern
            destination = out_lane.getEdge().getToNode().getID()
            lane = lanes.setdefault(
                in_lane.getID(), {"approach": approach, "dests": set(), "links": []}
            )
            lane["dests"].add(destination)
            lane["links"].append(link_index)
            link_destination[link_index] = destination
    # (approach, exit) -> the lanes serving it; a movement's flow is split evenly over them
    serving: dict[tuple[str, str], list[str]] = {}
    for lane_id in sorted(lanes):
        for destination in sorted(lanes[lane_id]["dests"]):
            serving.setdefault((lanes[lane_id]["approach"], destination), []).append(lane_id)
    lane_demand = dict.fromkeys(lanes, 0.0)
    for movement, flow in sorted(flows.items()):
        for lane_id in serving.get(movement, []):
            lane_demand[lane_id] += flow / len(serving[movement])
    # one constraint per link with demand: its lane's whole flow needs green in a phase serving it
    rows, ratios = [], []
    for lane_id in sorted(lanes):
        if lane_demand[lane_id] <= 0:
            continue
        lane = lanes[lane_id]
        kinds = {
            movement_kind(net, lane["approach"], destination) for destination in lane["dests"]
        }
        lane_saturation = SATURATION_FLOW * (
            RIGHT_ONLY_FACTOR
            if kinds == {"right"}
            else LEFT_ONLY_FACTOR
            if kinds == {"left"}
            else 1.0
        )
        for link_index in lane["links"]:
            if flows.get((lane["approach"], link_destination[link_index]), 0.0) <= 0:
                continue
            rows.append(
                [
                    1.0 if phases[phase_index].state[link_index] in "Gg" else 0.0
                    for phase_index in green_index
                ]
            )
            ratios.append(lane_demand[lane_id] / lane_saturation)
    total_green_share, green_shares = min_green_shares(
        np.array(rows).reshape(-1, len(green_index)), np.array(ratios)
    )
    degree_of_saturation = total_green_share / (1 - lost / MAX_CYCLE)
    scale = min(1.0, TARGET_X / degree_of_saturation) if degree_of_saturation > 0 else 1.0
    cycle, durations = _retime(
        [phase.duration for phase in phases], green_index, list(green_shares * scale), lost
    )
    return SignalPlan(
        x=degree_of_saturation,
        scale=scale,
        lost=lost,
        green_index=green_index,
        green_shares=[float(share) for share in green_shares],
        cycle=cycle,
        durations=durations,
    )


def _retime(
    durations: list[float], green_index: list[int], green_shares: list[float], lost: float
) -> tuple[float, list[float]]:
    """
    Equal degree of saturation RETIME_X per phase at the shortest feasible cycle.

    Args:
        durations: the program's phase durations, s.
        green_index: indices of the green phases.
        green_shares: green share every green phase needs for the (scaled) demand.
        lost: lost time per cycle, s.

    Returns:
        (cycle, phase durations): the green phases re-timed, the other phases unchanged.
    """

    def time_needed(cycle_length: float) -> float:
        """Greens at degree of saturation RETIME_X (at least MIN_GREEN) plus lost time, s."""
        return (
            sum(max(MIN_GREEN, share * cycle_length / RETIME_X) for share in green_shares) + lost
        )

    cycle = next(
        (
            float(cycle_length)
            for cycle_length in range(int(MIN_CYCLE), int(MAX_CYCLE) + 1)
            if time_needed(cycle_length) <= cycle_length
        ),
        MAX_CYCLE,
    )
    greens = [max(MIN_GREEN, share * cycle / RETIME_X) for share in green_shares]
    # distribute the time left in proportion to the shares, or take it from the greens above
    # MIN_GREEN in proportion to their excess
    spare = cycle - lost - sum(greens)
    total = sum(green_shares)
    if spare > 0:
        greens = [
            green + spare * (share / total if total > 0 else 1 / len(green_shares))
            for green, share in zip(greens, green_shares, strict=False)
        ]
    elif spare < 0:
        flexible = sum(green - MIN_GREEN for green in greens)
        greens = [
            MIN_GREEN + (green - MIN_GREEN) * max(0.0, (flexible + spare) / flexible)
            if flexible > 0
            else green
            for green in greens
        ]
    # displayed green = effective green + start-up loss, in whole seconds (sumolib reads integer
    # durations); largest remainders keep the cycle length
    displayed = [float(green) + STARTUP_LOST for green in greens]
    whole = [math.floor(duration) for duration in displayed]
    for position in sorted(
        range(len(displayed)), key=lambda position: whole[position] - displayed[position]
    )[: round(sum(displayed)) - sum(whole)]:
        whole[position] += 1
    new_durations = [float(duration) for duration in durations]
    for index, green in zip(green_index, whole, strict=True):
        new_durations[index] = float(green)
    return cycle, new_durations


def retimed_net(net_text: str, durations: list[float]) -> str:
    """
    The net file text with TL's program durations replaced, in phase order.

    Args:
        net_text: the network file's text.
        durations: new duration of every phase of TL's program, s.

    Returns:
        The modified text.
    """
    start = net_text.index('<tlLogic id="TL"')
    end = net_text.index("</tlLogic>", start)
    remaining_durations = iter(durations)
    block = re.sub(
        r'(<phase duration=")([0-9.]+)(")',
        lambda match: f"{match.group(1)}{_seconds(next(remaining_durations))}{match.group(3)}",
        net_text[start:end],
    )
    return net_text[:start] + block + net_text[end:]


def _seconds(value: float) -> str:
    """A duration as written to the net file: without decimals if it is a whole number."""
    return str(int(value)) if float(value).is_integer() else str(value)
