"""
himcm_model.py
================

This module defines data structures and functions for modeling emergency
evacuation sweeps in multi‑floor buildings. The goal is to provide
simple, extensible classes for rooms, edges, and responders, and a
simulation framework that assigns responders to rooms in a greedy manner
based on dynamic priorities and estimated travel/clear times. This
prototype is designed for demonstration purposes in a HiMCM context.

Key features:
  • Graph representation of the building, including rooms and
    intersections. Edges carry travel times.
  • Room attributes (area, clutter index, number of occupants,
    triage probability vector) that determine the time to search and
    rescue.
  • Precomputation of all‑pairs shortest path distances using a
    simple Dijkstra implementation.
  • Greedy assignment heuristic for multiple responders that
    considers a benefit‑per‑time ratio to decide which room to
    search next. Rooms requiring multiple verifications are
    automatically requeued until the required number of visits is
    satisfied.
  • Simple reporting of total completion time, per‑responder
    schedules, and coverage efficiency.

This module intentionally avoids external dependencies such as
networkx. It uses only the Python standard library.

Usage:
    python himcm_model.py

This will run a demo on two example layouts and print the results.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Set


# ----------------------------
# Data Structures
# ----------------------------

@dataclass
class Room:
    """Represents a room or intersection in the building graph."""
    id: str
    floor: int
    area: float  # in square meters
    clutter: float  # clutter index (0–1)
    n_people: int  # expected number of occupants
    triage_probs: Dict[str, float]  # e.g. {'G':0.6,'Y':0.3,'R':0.1,'B':0.0}
    priority: float = 1.0  # base priority weight (e.g. daycare > office)
    redundancy: int = 1  # number of required verifications
    distinct_required: bool = False  # whether different agents must verify
    visits_done: int = 0
    verifiers: Set[int] = field(default_factory=set)
    est_clear_time: float = 0.0  # updated by EWMA

    def base_clear_time(self, alpha: float, beta: float, gamma: float,
                        triage_times: Dict[str, float]) -> float:
        """Compute baseline time to clear (scan + expected rescue time)."""
        scan = alpha * self.area + beta * self.clutter + gamma
        rescue = sum(self.n_people * self.triage_probs[tag] * triage_times.get(tag, 0.0)
                     for tag in self.triage_probs)
        return scan + rescue


@dataclass
class Edge:
    """Represents a traversable connection between two rooms."""
    u: str
    v: str
    travel_time: float  # minutes to traverse


class BuildingGraph:
    """Graph containing rooms and weighted edges."""
    def __init__(self):
        self.rooms: Dict[str, Room] = {}
        self.adj: Dict[str, List[Tuple[str, float]]] = {}

    def add_room(self, room: Room) -> None:
        self.rooms[room.id] = room
        self.adj.setdefault(room.id, [])

    def add_edge(self, edge: Edge) -> None:
        self.adj.setdefault(edge.u, []).append((edge.v, edge.travel_time))
        self.adj.setdefault(edge.v, []).append((edge.u, edge.travel_time))

    def shortest_paths(self, source: str) -> Dict[str, float]:
        """Compute shortest travel times from source using Dijkstra."""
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


class SweepSimulation:
    def __init__(self, building: BuildingGraph, responders: List[Responder],
                 alpha: float, beta: float, gamma: float,
                 triage_times: Dict[str, float],
                 ewma_rho: float = 0.3,
                 priority_weight: float = 5.0,
                 redundancy_weight: float = 10.0,
                 distinct_penalty: float = 5.0):
        self.building = building
        self.responders = responders
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.triage_times = triage_times
        self.ewma_rho = ewma_rho
        self.priority_weight = priority_weight
        self.redundancy_weight = redundancy_weight
        self.distinct_penalty = distinct_penalty
        for room in building.rooms.values():
            base = room.base_clear_time(alpha, beta, gamma, triage_times)
            room.est_clear_time = base
        self.distances = building.all_pairs_shortest()

    def simulate(self) -> Tuple[float, Dict[int, List[str]]]:
        for resp in self.responders:
            resp.schedule = []
            resp.time = 0.0
        remaining = {room_id for room_id, room in self.building.rooms.items()
                     if room.redundancy > 0}
        while remaining:
            assignments: Dict[int, str] = {}
            for resp in self.responders:
                if not remaining:
                    break
                candidates: List[Tuple[float, str]] = []
                for room_id in remaining:
                    room = self.building.rooms[room_id]
                    dist = self.distances[resp.start_room][room_id]
                    clear_est = room.est_clear_time
                    redundancy_pressure = max(0, room.redundancy - room.visits_done)
                    same_agent_penalty = 0.0
                    if room.distinct_required and resp.id in room.verifiers:
                        same_agent_penalty = self.distinct_penalty
                    numerator = (self.priority_weight * room.priority +
                                self.redundancy_weight * redundancy_pressure)
                    denominator = dist + clear_est + 1e-6
                    score = numerator / denominator - same_agent_penalty
                    candidates.append((-score, room_id))
                if not candidates:
                    continue
                heapq.heapify(candidates)
                _, best_room = heapq.heappop(candidates)
                assignments[resp.id] = best_room
            if not assignments:
                break
            for resp in self.responders:
                if resp.id not in assignments:
                    continue
                room_id = assignments[resp.id]
                room = self.building.rooms[room_id]
                travel = self.distances[resp.start_room][room_id]
                resp.time += travel
                resp.start_room = room_id
                search_time = room.est_clear_time
                resp.time += search_time
                resp.schedule.append(room_id)
                room.visits_done += 1
                room.verifiers.add(resp.id)
                if room.visits_done >= room.redundancy:
                    remaining.discard(room_id)
                observed = room.base_clear_time(self.alpha, self.beta, self.gamma,
                                                self.triage_times)
                room.est_clear_time = ((1 - self.ewma_rho) * room.est_clear_time +
                                       self.ewma_rho * observed)
        makespan = max(resp.time for resp in self.responders)
        schedules = {resp.id: resp.schedule for resp in self.responders}
        return makespan, schedules


def build_example_layout1() -> Tuple[BuildingGraph, List[Responder]]:
    g = BuildingGraph()
    g.add_room(Room('H0', floor=1, area=5.0, clutter=0.0, n_people=0,
                    triage_probs={'G':0.0,'Y':0.0,'R':0.0,'B':1.0}, priority=0.5))
    g.add_room(Room('H1', floor=1, area=5.0, clutter=0.0, n_people=0,
                    triage_probs={'G':0.0,'Y':0.0,'R':0.0,'B':1.0}, priority=0.5))
    rooms_data = [
        ('R1', 20.0, 0.3, 2, {'G':0.8,'Y':0.2,'R':0.0,'B':0.0}, 1.0),
        ('R2', 25.0, 0.6, 3, {'G':0.6,'Y':0.3,'R':0.1,'B':0.0}, 1.2),
        ('R3', 15.0, 0.2, 1, {'G':1.0,'Y':0.0,'R':0.0,'B':0.0}, 0.8),
        ('R4', 18.0, 0.4, 2, {'G':0.7,'Y':0.2,'R':0.1,'B':0.0}, 1.0),
        ('R5', 22.0, 0.5, 4, {'G':0.5,'Y':0.3,'R':0.2,'B':0.0}, 1.5),
        ('R6', 30.0, 0.7, 5, {'G':0.4,'Y':0.4,'R':0.2,'B':0.0}, 2.0),
    ]
    for rid, area, clutter, n, tri_probs, prio in rooms_data:
        g.add_room(Room(rid, floor=1, area=area, clutter=clutter, n_people=n,
                        triage_probs=tri_probs, priority=prio, redundancy=2,
                        distinct_required=True))
    edges = [
        ('H0','R1'), ('R1','R2'), ('R2','R3'), ('R3','H1'),
        ('H0','R4'), ('R4','R5'), ('R5','R6'), ('R6','H1'),
    ]
    for u,v in edges:
        g.add_edge(Edge(u, v, 1.0))
    responders = [Responder(1, 'H0'), Responder(2, 'H1')]
    return g, responders


def build_example_layout2() -> Tuple[BuildingGraph, List[Responder]]:
    g = BuildingGraph()
    g.add_room(Room('H0', floor=1, area=5.0, clutter=0.0, n_people=0,
                    triage_probs={'G':0.0,'Y':0.0,'R':0.0,'B':1.0}, priority=0.5))
    g.add_room(Room('H1', floor=2, area=5.0, clutter=0.0, n_people=0,
                    triage_probs={'G':0.0,'Y':0.0,'R':0.0,'B':1.0}, priority=0.5))
    rooms_data_floor1 = [
        ('R1', 18.0, 0.4, 2, {'G':0.8,'Y':0.1,'R':0.1,'B':0.0}, 1.0),
        ('R2', 20.0, 0.5, 3, {'G':0.6,'Y':0.2,'R':0.2,'B':0.0}, 1.3),
        ('R3', 30.0, 0.7, 4, {'G':0.5,'Y':0.3,'R':0.2,'B':0.0}, 1.8),
    ]
    rooms_data_floor2 = [
        ('R4', 25.0, 0.6, 3, {'G':0.7,'Y':0.2,'R':0.1,'B':0.0}, 1.2),
        ('R5', 15.0, 0.3, 1, {'G':1.0,'Y':0.0,'R':0.0,'B':0.0}, 0.7),
        ('R6', 35.0, 0.8, 5, {'G':0.4,'Y':0.4,'R':0.2,'B':0.0}, 2.2),
    ]
    for rid, area, clutter, n, tri_probs, prio in rooms_data_floor1:
        g.add_room(Room(rid, floor=1, area=area, clutter=clutter, n_people=n,
                        triage_probs=tri_probs, priority=prio, redundancy=2, distinct_required=True))
    for rid, area, clutter, n, tri_probs, prio in rooms_data_floor2:
        g.add_room(Room(rid, floor=2, area=area, clutter=clutter, n_people=n,
                        triage_probs=tri_probs, priority=prio, redundancy=2, distinct_required=True))
    edges_floor1 = [('H0','R1'), ('R1','R2'), ('R2','R3')]
    for u,v in edges_floor1:
        g.add_edge(Edge(u, v, 1.0))
    edges_floor2 = [('H1','R4'), ('R4','R5'), ('R5','R6')]
    for u,v in edges_floor2:
        g.add_edge(Edge(u, v, 1.0))
    g.add_edge(Edge('R3','R4', 1.5))
    responders = [Responder(1,'H0'), Responder(2,'R2'), Responder(3,'H1')]
    return g, responders


def demo() -> None:
    alpha = 0.05
    beta = 1.0
    gamma = 1.0
    triage_times = {'G': 0.5, 'Y': 1.0, 'R': 2.0, 'B': 0.0}
    # Layout 1
    g1, resp1 = build_example_layout1()
    sim1 = SweepSimulation(g1, resp1, alpha, beta, gamma, triage_times,
                           ewma_rho=0.3, priority_weight=5.0,
                           redundancy_weight=10.0, distinct_penalty=5.0)
    makespan1, schedules1 = sim1.simulate()
    print("Layout 1 results:")
    print(f"  Makespan: {makespan1:.2f} minutes")
    for rid, sched in schedules1.items():
        print(f"  Responder {rid}: order = {sched}")
    rooms_total1 = len(g1.rooms) - 2
    coverage1 = sum(g1.rooms[r].visits_done >= g1.rooms[r].redundancy
                    for r in g1.rooms if r not in ('H0','H1'))
    print(f"  Coverage: {coverage1}/{rooms_total1} rooms fully verified")
    print()
    # Layout 2
    g2, resp2 = build_example_layout2()
    sim2 = SweepSimulation(g2, resp2, alpha, beta, gamma, triage_times,
                           ewma_rho=0.3, priority_weight=5.0,
                           redundancy_weight=10.0, distinct_penalty=5.0)
    makespan2, schedules2 = sim2.simulate()
    print("Layout 2 results:")
    print(f"  Makespan: {makespan2:.2f} minutes")
    for rid, sched in schedules2.items():
        print(f"  Responder {rid}: order = {sched}")
    rooms_total2 = len(g2.rooms) - 2
    coverage2 = sum(g2.rooms[r].visits_done >= g2.rooms[r].redundancy
                    for r in g2.rooms if r not in ('H0','H1'))
    print(f"  Coverage: {coverage2}/{rooms_total2} rooms fully verified")


if __name__ == '__main__':
    demo()