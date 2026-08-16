"""
core/engine.py

Demand-prediction and route-optimisation engine for the Freetown Route
Optimiser prototype. This is the same logic validated in the dissertation's
Chapter Four, adapted into a Django-callable module.

The model is trained once at process start (see apps.py) from the sample
dataset in data/sample_demand_dataset.csv, exactly as in the dissertation's
prototype.py script, so results are reproducible and consistent with the
numbers reported in Chapter Four.
"""
import os
import math
import time
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "sample_demand_dataset.csv")

# ---------------------------------------------------------------------------
# Real-world coordinates (lat, lon) for each node, sourced from actual
# Freetown, Sierra Leone geography rather than an abstract grid. "Tombo
# Junction" is modelled at the Hastings/Jui waypoint on the Waterloo-Freetown
# highway (not the coastal village of Tombo itself), matching how it is used
# in the route network below.
# ---------------------------------------------------------------------------
COORDS = {
    "Waterloo": (8.3384, -13.0730),
    "Tombo Junction": (8.3760, -13.1190),
    "Freetown CBD": (8.4840, -13.2299),   # Cotton Tree / State House
    "Wellington": (8.4694, -13.1697),
    "Calaba Town": (8.4590, -13.1490),
    "Congo Cross": (8.4757, -13.2454),
    "Lumley": (8.4646, -13.2833),
    "Aberdeen": (8.4885, -13.2916),
    "East End": (8.4870, -13.2080),
    "Kissy": (8.4826, -13.1875),
    "Hill Station": (8.4650, -13.2500),
    "Regent": (8.4380, -13.2270),
}


def haversine_km(a, b):
    """Great-circle distance in km between two (lat, lon) points."""
    lat1, lon1 = a
    lat2, lon2 = b
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


# Fastest speed (km/h) attainable on any corridor in this network, free of
# congestion. Used as the A* heuristic's speed bound so the heuristic never
# overestimates the true cost (admissibility).
MAX_ROAD_SPEED_KMH = 32

# ---------------------------------------------------------------------------
# Network graph: 5 representative Freetown corridors. Each edge's travel
# time is derived from the real road distance between its endpoints (great-
# circle distance x a circuity factor approximating actual road curvature)
# divided by a realistic average speed for that corridor type: faster on the
# Waterloo-Freetown highway, slower through congested inner-city roads and
# winding hill roads up to Hill Station/Regent.
# ---------------------------------------------------------------------------
_EDGE_SPECS = [
    # (u, v, avg speed km/h, road circuity factor vs. straight-line distance)
    ("Waterloo", "Tombo Junction", 32, 1.25),
    ("Tombo Junction", "Freetown CBD", 28, 1.30),
    ("Freetown CBD", "Wellington", 16, 1.30),
    ("Wellington", "Calaba Town", 17, 1.25),
    ("Freetown CBD", "Congo Cross", 15, 1.20),
    ("Congo Cross", "Lumley", 18, 1.20),
    ("Lumley", "Aberdeen", 17, 1.20),
    ("Wellington", "East End", 16, 1.25),
    ("East End", "Kissy", 15, 1.20),
    ("Kissy", "Wellington", 15, 1.20),
    ("Freetown CBD", "Hill Station", 20, 1.30),
    ("Hill Station", "Regent", 20, 1.35),
    # Direct roads missing from the original 5-corridor sketch: these are
    # real, short links that were previously forcing large detours (e.g.
    # Hill Station -> Lumley routing all the way via Freetown CBD + Congo
    # Cross for a trip that's actually a short hop down the Spur Road).
    ("Hill Station", "Lumley", 22, 1.40),      # Spur Road (winding hill descent)
    ("Freetown CBD", "East End", 13, 1.15),    # Kissy Street / Fourah Bay Road
    ("Congo Cross", "Hill Station", 15, 1.20), # King Harman Road
]


def _build_edges():
    edges = []
    for u, v, speed, circuity in _EDGE_SPECS:
        road_km = haversine_km(COORDS[u], COORDS[v]) * circuity
        minutes = road_km / speed * 60
        edges.append((u, v, round(minutes, 1)))
    return edges


EDGES = _build_edges()

ROUTES = {
    "R1": ("Waterloo", "Freetown CBD", "Waterloo - Tombo Junction - Freetown (city centre)"),
    "R2": ("Freetown CBD", "Calaba Town", "Freetown - Wellington - Calaba Town"),
    "R3": ("Congo Cross", "Aberdeen", "Congo Cross - Lumley - Aberdeen"),
    "R4": ("East End", "Wellington", "East End - Kissy - Wellington"),
    "R5": ("Freetown CBD", "Regent", "Freetown city centre - Hill Station - Regent"),
}

TIME_BANDS = ["morning_peak", "midday", "evening_peak", "night"]
DAY_TYPES = ["weekday", "weekend"]
MODES = ["poda-poda", "okada", "keke", "taxi"]

CAT_COLS = ["route_id", "time_band", "day_type", "mode"]


def build_graph():
    G = nx.Graph()
    for u, v, w in EDGES:
        G.add_edge(u, v, base_time=w)
    return G


def heuristic(u, v):
    """Admissible A* heuristic: straight-line road time at the fastest
    possible corridor speed, so it never overestimates true travel time."""
    return haversine_km(COORDS[u], COORDS[v]) / MAX_ROAD_SPEED_KMH * 60


class Engine:
    """Loads data, trains the demand model, and answers routing queries."""

    def __init__(self):
        self.df = pd.read_csv(DATA_PATH)
        self.enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        X_cat = self.enc.fit_transform(self.df[CAT_COLS])
        X_num = self.df[["historical_avg_demand"]].values
        X = np.hstack([X_cat, X_num])
        y = self.df["demand_level"].values

        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.model.fit(X, y)

        self.route_base_demand = (
            self.df.groupby("route_id")["historical_avg_demand"].mean().to_dict()
        )
        self.graph = build_graph()

    def predict_demand(self, route_id, time_band, day_type, mode="poda-poda"):
        hist = self.route_base_demand.get(route_id, 50.0)
        row = pd.DataFrame([{
            "route_id": route_id, "time_band": time_band, "day_type": day_type,
            "mode": mode, "historical_avg_demand": hist,
        }])
        x_cat = self.enc.transform(row[CAT_COLS])
        x_num = row[["historical_avg_demand"]].values
        x = np.hstack([x_cat, x_num])
        return float(self.model.predict(x)[0])

    def weighted_graph(self, demand_level):
        Gw = self.graph.copy()
        factor = 1 + (demand_level / 100) * 0.6
        for u, v, d in Gw.edges(data=True):
            d["weight"] = d["base_time"] * factor
        return Gw

    def find_route_id(self, origin, destination):
        for rid, (o, d, _) in ROUTES.items():
            if (o, d) == (origin, destination) or (d, o) == (origin, destination):
                return rid
        return None

    def optimise(self, origin, destination, time_band, day_type, mode="poda-poda"):
        route_id = self.find_route_id(origin, destination) or "R1"
        demand = self.predict_demand(route_id, time_band, day_type, mode)
        Gw = self.weighted_graph(demand)

        t0 = time.perf_counter()
        dij_path = nx.dijkstra_path(Gw, origin, destination, weight="weight")
        dij_len = nx.dijkstra_path_length(Gw, origin, destination, weight="weight")
        dij_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        astar_path = nx.astar_path(Gw, origin, destination, heuristic=heuristic, weight="weight")
        astar_len = nx.astar_path_length(Gw, origin, destination, heuristic=heuristic, weight="weight")
        astar_ms = (time.perf_counter() - t0) * 1000

        return {
            "route_id": route_id,
            "predicted_demand": round(demand, 1),
            "dijkstra_path": dij_path,
            "dijkstra_length_min": round(dij_len, 1),
            "dijkstra_time_ms": round(dij_ms, 4),
            "astar_path": astar_path,
            "astar_length_min": round(astar_len, 1),
            "astar_time_ms": round(astar_ms, 4),
            "paths_match": dij_path == astar_path,
        }


# Singleton engine instance, created once when Django starts (see apps.py)
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = Engine()
    return _engine
