"""
dynamic_sweep.py
=================

This module implements a dynamic frontier approach for solving the
emergency evacuation sweep problem described in the 2025 HiMCM
Problem A.  It defines data structures for rooms, edges, responders,
and a simulation class that maintains global and per‐agent dynamic
lists of tasks (rooms to be searched).  Each room has an evolving
weight reflecting its priority and redundancy pressure, and an
estimated clear time that is updated as responders accumulate
experience.  Responders are assigned to tasks in a greedy manner
based on a benefit‐per‐time ratio.  Reservations prevent agents
from duplicating work and enforce redundancy requirements.  This
module provides helper functions to build example building layouts
and run simulations.

Key differences from the baseline `himcm_model.py` prototype:
• Explicit per‐room weight array `weights` that starts with the
    room's priority and increases when redundancy requires additional
    visits.
• Explicit per‐room time estimate array `c_hat` that is updated
    using an exponentially weighted moving average (EWMA) after each
    observation of the true clear time.
• Per‐agent scoring for each room `score_i[v] = weights[v] / (dist_i[v] + c_hat[v])`
    which balances high priority with low travel and clear time.
• A reservation mechanism that ensures no two responders take the
    same room concurrently and that distinct verifiers are used
    when required.

Usage:
    python dynamic_sweep.py

This will run demos on two example layouts and print the results.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Set


@dataclass
class Room:
    """Represents a room or intersection in the building graph."""
    id: str
    floor: int
    area: float  # m²
    clutter: float  # clutter index (0–1)
    n_people: int  # expected occupants
    triage_probs: Dict[str, float]  # probabilities for triage tags
    priority: float = 1.0  # base priority weight
    redundancy: int = 1  # required number of verifications
    distinct_required: bool = False  # if two different agents must verify
    visits_done: int = 0
    verifiers: Set[int] = field(default_factory=set)

    def base_clear_time(self, alpha: float, beta: float, gamma: float,
                        triage_times: Dict[str, float]) -> float:
        """Compute the baseline time to clear the room (scan + expected rescue)."""
        scan = alpha * self.area + beta * self.clutter + gamma
        rescue = 0.0
        for tag, prob in self.triage_probs.items():
            rescue += self.n_people * prob * triage_times.get(tag, 0.0)
        return scan + rescue


@dataclass
class Edge:
    """Represents a traversable connection between two rooms."""
    u: str
    v: str
    travel_time: float  # minutes to traverse


class BuildingGraph:
    """Graph data structure for rooms and weighted edges."""
    def __init__(self) -> None:
        self.rooms: Dict[str, Room] = {}
        self.adj: Dict[str, List[Tuple[str, float]]] = {}

    def add_room(self, room: Room) -> None:
        self.rooms[room.id] = room
        self.adj.setdefault(room.id, [])

    def add_edge(self, edge: Edge) -> None:
        self.adj.setdefault(edge.u, []).append((edge.v, edge.travel_time))
        self.adj.setdefault(edge.v, []).append((edge.u, edge.travel_time))

    def shortest_paths(self, source: str) -> Dict[str, float]:
        """Compute single‐source shortest path distances (Dijkstra)."""
        dist: Dict[str, float] = {node: float('inf') for node in self.rooms}
        dist[source] = 0.0
        pq: List[Tuple[float, str]] = [(0.0, source)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, w in self.adj.get(u, []):
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist

    def all_pairs_shortest(self) -> Dict[str, Dict[str, float]]:
        """Precompute all pairs shortest paths for all nodes."""
        apsp: Dict[str, Dict[str, float]] = {}
        for node in self.rooms:
            apsp[node] = self.shortest_paths(node)
        return apsp


@dataclass
class Responder:
    id: int
    start_room: str
    schedule: List[str] = field(default_factory=list)
    time: float = 0.0


class DynamicFrontierSimulation:
    """Simulation using a dynamic frontier with global weights and per‐agent costs."""
    def __init__(self, building: BuildingGraph, responders: List[Responder],
                alpha: float, beta: float, gamma: float,
                triage_times: Dict[str, float],
                rho: float = 0.3,
                redundancy_gain: float = 2.0,
                min_lag: float = 0.0) -> None:
        """
        Create the simulation.

        Parameters
        ----------
        building : BuildingGraph
            The building layout graph.
        responders : List[Responder]
            The list of responder agents.
        alpha, beta, gamma : float
            Coefficients for scan time = alpha * area + beta * clutter + gamma.
        triage_times : Dict[str,float]
            Rescue times per triage tag {G, Y, R, B}.
        rho : float, optional
            EWMA smoothing factor for clear time updates.
        redundancy_gain : float, optional
            Factor by which to increase task weight after each required visit.
        min_lag : float, optional
            Minimum time separation between visits to the same room for verification.
        """
        self.building = building
        self.responders = responders
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.triage_times = triage_times
        self.rho = rho
        self.redundancy_gain = redundancy_gain
        self.min_lag = min_lag
        # Precompute distances between rooms
        self.distances = building.all_pairs_shortest()
        # Initialize dynamic arrays
        self.weights: Dict[str, float] = {}
        self.c_hat: Dict[str, float] = {}
        for rid, room in building.rooms.items():
            # weight starts with base priority (e.g. daycare vs office)
            self.weights[rid] = room.priority
            # c_hat starts at baseline clear time
            base = room.base_clear_time(alpha, beta, gamma, triage_times)
            self.c_hat[rid] = base
        # Track when a room was last visited to enforce lag
        self.last_visit_time: Dict[str, float] = {rid: -float('inf') for rid in building.rooms}

    def simulate(self) -> Tuple[float, Dict[int, List[str]]]:
        """Run the simulation until all required verifications are complete."""
        # Initialize responder states
        for resp in self.responders:
            resp.schedule = []
            resp.time = 0.0
        # Initialize per‐room visit counts
        visits_done: Dict[str, int] = {rid: 0 for rid in self.building.rooms}
        verifiers: Dict[str, Set[int]] = {rid: set() for rid in self.building.rooms}
        required = {rid for rid, room in self.building.rooms.items() if room.redundancy > 0}
        # Main loop
        while required:
            assignments: Dict[int, str] = {}
            scores: Dict[int, Tuple[float, str]] = {}
            # Evaluate tasks for each responder
            for resp in self.responders:
                best_score = None
                best_room: Optional[str] = None
                for v in required:
                    room = self.building.rooms[v]
                    # Skip if min lag not satisfied
                    if resp.time < self.last_visit_time[v] + self.min_lag:
                        continue
                    # Enforce distinct verifier if needed
                    if room.distinct_required and resp.id in verifiers[v]:
                        continue
                    # Travel distance from current pos to v
                    dist = self.distances[resp.start_room][v]
                    total_time = dist + self.c_hat[v]
                    if total_time <= 0:
                        continue
                    # Score: benefit/time
                    score = self.weights[v] / total_time
                    if (best_score is None) or (score > best_score):
                        best_score = score
                        best_room = v
                if best_room is not None:
                    scores[resp.id] = (best_score, best_room)
            # If no assignments possible (e.g. due to lag constraints), advance time of all responders slightly
            if not scores:
                # advance the earliest responder by small dt to break deadlock
                dt = 0.01
                for resp in self.responders:
                    resp.time += dt
                continue
            # Resolve conflicts: if multiple responders choose same room, pick highest score
            chosen_rooms: Dict[str, int] = {}
            for rid, (score, room_id) in scores.items():
                if room_id not in chosen_rooms or score > scores[chosen_rooms[room_id]][0]:
                    chosen_rooms[room_id] = rid
            # Execute assignments
            for room_id, rid in chosen_rooms.items():
                resp = next(r for r in self.responders if r.id == rid)
                room = self.building.rooms[room_id]
                # Travel
                travel_time = self.distances[resp.start_room][room_id]
                resp.time += travel_time
                resp.start_room = room_id
                # Search/rescue time
                clear_time = self.c_hat[room_id]
                resp.time += clear_time
                resp.schedule.append(room_id)
                # Update dynamic arrays
                observed = room.base_clear_time(self.alpha, self.beta, self.gamma,
                                                self.triage_times)
                self.c_hat[room_id] = (1.0 - self.rho) * self.c_hat[room_id] + self.rho * observed
                visits_done[room_id] += 1
                verifiers[room_id].add(resp.id)
                self.last_visit_time[room_id] = resp.time
                # If still requires more visits, bump weight
                if visits_done[room_id] < room.redundancy:
                    self.weights[room_id] *= (1.0 + self.redundancy_gain)
                else:
                    required.discard(room_id)
        # Compute makespan and schedules
        makespan = max(resp.time for resp in self.responders)
        schedules = {resp.id: resp.schedule for resp in self.responders}
        return makespan, schedules


def build_layout_a() -> Tuple[BuildingGraph, List[Responder]]:
    """Builds a single‐floor test layout similar to Problem A figure."""
    g = BuildingGraph()
    # H0 and H1 are hallway nodes / exits
    g.add_room(Room('H0', floor=1, area=5.0, clutter=0.0, n_people=0,
                    triage_probs={'G':0.0,'Y':0.0,'R':0.0,'B':1.0}, priority=0.5))
    g.add_room(Room('H1', floor=1, area=5.0, clutter=0.0, n_people=0,
                    triage_probs={'G':0.0,'Y':0.0,'R':0.0,'B':1.0}, priority=0.5))
    # Six rooms connected via two branches of hallways
    rooms = [
        ('R1',20.0,0.3,2,{'G':0.8,'Y':0.2,'R':0.0,'B':0.0},1.0),
        ('R2',25.0,0.6,3,{'G':0.6,'Y':0.3,'R':0.1,'B':0.0},1.2),
        ('R3',15.0,0.2,1,{'G':1.0,'Y':0.0,'R':0.0,'B':0.0},0.8),
        ('R4',18.0,0.4,2,{'G':0.7,'Y':0.2,'R':0.1,'B':0.0},1.0),
        ('R5',22.0,0.5,4,{'G':0.5,'Y':0.3,'R':0.2,'B':0.0},1.5),
        ('R6',30.0,0.7,5,{'G':0.4,'Y':0.4,'R':0.2,'B':0.0},2.0),
    ]
    for rid, area, clutter, n, tri_probs, prio in rooms:
        g.add_room(Room(rid, floor=1, area=area, clutter=clutter, n_people=n,
                        triage_probs=tri_probs, priority=prio, redundancy=2,
                        distinct_required=True))
    # Connect hallways (two branches off H0 and H1)
    edges = [
        ('H0','R1'), ('R1','R2'), ('R2','R3'), ('R3','H1'),
        ('H0','R4'), ('R4','R5'), ('R5','R6'), ('R6','H1'),
    ]
    for u, v in edges:
        g.add_edge(Edge(u, v, 1.0))
    responders = [Responder(1,'H0'), Responder(2,'H1')]
    return g, responders


def build_layout_b() -> Tuple[BuildingGraph, List[Responder]]:
    """Builds a two‐floor test layout with stair connection."""
    g = BuildingGraph()
    # Hallways on each floor
    g.add_room(Room('H0',1,5.0,0.0,0,{'G':0.0,'Y':0.0,'R':0.0,'B':1.0},priority=0.5))
    g.add_room(Room('H1',2,5.0,0.0,0,{'G':0.0,'Y':0.0,'R':0.0,'B':1.0},priority=0.5))
    # Floor1 rooms
    floor1 = [
        ('R1',18.0,0.4,2,{'G':0.8,'Y':0.1,'R':0.1,'B':0.0},1.0),
        ('R2',20.0,0.5,3,{'G':0.6,'Y':0.2,'R':0.2,'B':0.0},1.3),
        ('R3',30.0,0.7,4,{'G':0.5,'Y':0.3,'R':0.2,'B':0.0},1.8),
    ]
    for rid, area, clutter, n, tri_probs, prio in floor1:
        g.add_room(Room(rid,1,area,clutter,n,tri_probs,prio,2,True))
    # Floor2 rooms
    floor2 = [
        ('R4',25.0,0.6,3,{'G':0.7,'Y':0.2,'R':0.1,'B':0.0},1.2),
        ('R5',15.0,0.3,1,{'G':1.0,'Y':0.0,'R':0.0,'B':0.0},0.7),
        ('R6',35.0,0.8,5,{'G':0.4,'Y':0.4,'R':0.2,'B':0.0},2.2),
    ]
    for rid, area, clutter, n, tri_probs, prio in floor2:
        g.add_room(Room(rid,2,area,clutter,n,tri_probs,prio,2,True))
    # Floor1 connections
    for u, v in [('H0','R1'), ('R1','R2'), ('R2','R3')]:
        g.add_edge(Edge(u,v,1.0))
    # Floor2 connections
    for u, v in [('H1','R4'), ('R4','R5'), ('R5','R6')]:
        g.add_edge(Edge(u,v,1.0))
    # Stair between R3 and R4
    g.add_edge(Edge('R3','R4',1.5))
    responders = [Responder(1,'H0'), Responder(2,'R2'), Responder(3,'H1')]
    return g, responders


def demo() -> None:
    """Run demo simulations on example layouts and print results."""
    # Coefficients for scan and rescue times
    alpha = 0.05
    beta = 1.0
    gamma = 1.0
    triage_times = {'G':0.5,'Y':1.0,'R':2.0,'B':0.0}
    print("== Layout A (single floor) ==")
    g1, resp1 = build_layout_a()
    sim1 = DynamicFrontierSimulation(g1, resp1, alpha, beta, gamma,
                                    triage_times, rho=0.3,
                                    redundancy_gain=0.5, min_lag=0.0)
    mk1, schedules1 = sim1.simulate()
    print(f"Makespan: {mk1:.2f} minutes")
    for rid, sched in schedules1.items():
        print(f"Responder {rid} path: {sched}")
    print()
    print("== Layout B (two floors) ==")
    g2, resp2 = build_layout_b()
    sim2 = DynamicFrontierSimulation(g2, resp2, alpha, beta, gamma,
                                    triage_times, rho=0.3,
                                    redundancy_gain=0.5, min_lag=0.0)
    mk2, schedules2 = sim2.simulate()
    print(f"Makespan: {mk2:.2f} minutes")
    for rid, sched in schedules2.items():
        print(f"Responder {rid} path: {sched}")


if __name__ == '__main__':
    demo()