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
import json
import math
import time
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "sample_demand_dataset.csv")
ROAD_NETWORK_PATH = os.path.join(BASE_DIR, "data", "road_network.json")

# ---------------------------------------------------------------------------
# Road network: node coordinates and edge geometry are no longer hand-guessed
# (straight-line distance x an assumed circuity factor). They are sourced
# from data/road_network.json, which was built by (1) geocoding every node
# name against OpenStreetMap/Nominatim to get its real-world (lat, lon), and
# (2) requesting the actual driving route between each connected pair from
# OSRM (router.project-osrm.org) to get the real road distance and the
# road-snapped polyline geometry (see the network-build note in README).
# Travel time per edge still uses a corridor-specific average speed (public
# transport is slower than free-flow car traffic due to stops/congestion),
# but it is now applied to the real routed road distance instead of an
# estimated one, and the map draws the roads actually driven rather than a
# straight line between two points.
# ---------------------------------------------------------------------------
with open(ROAD_NETWORK_PATH, encoding="utf-8") as _f:
    _ROAD_NETWORK = json.load(_f)

COORDS = {name: tuple(latlon) for name, latlon in _ROAD_NETWORK["nodes"].items()}

# Keyed both directions so path traversal in either direction can find geometry.
EDGE_GEOMETRY = {}
for _e in _ROAD_NETWORK["edges"]:
    EDGE_GEOMETRY[(_e["u"], _e["v"])] = _e["geometry"]
    EDGE_GEOMETRY[(_e["v"], _e["u"])] = list(reversed(_e["geometry"]))

EDGES = [(_e["u"], _e["v"], _e["base_time_min"]) for _e in _ROAD_NETWORK["edges"]]
EDGE_DISTANCE_KM = {(_e["u"], _e["v"]): _e["distance_km"] for _e in _ROAD_NETWORK["edges"]}
for _e in _ROAD_NETWORK["edges"]:
    EDGE_DISTANCE_KM[(_e["v"], _e["u"])] = _e["distance_km"]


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


def path_geometry(path):
    """Concatenate real road-snapped edge geometry along a node path."""
    coords = [list(COORDS[path[0]])]
    for u, v in zip(path, path[1:]):
        coords.extend(EDGE_GEOMETRY[(u, v)][1:])
    return coords


def path_distance_km(path):
    return round(sum(EDGE_DISTANCE_KM[(u, v)] for u, v in zip(path, path[1:])), 2)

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
            "dijkstra_geometry": path_geometry(dij_path),
            "dijkstra_distance_km": path_distance_km(dij_path),
            "astar_path": astar_path,
            "astar_length_min": round(astar_len, 1),
            "astar_time_ms": round(astar_ms, 4),
            "astar_geometry": path_geometry(astar_path),
            "astar_distance_km": path_distance_km(astar_path),
            "paths_match": dij_path == astar_path,
        }


# Singleton engine instance, created once when Django starts (see apps.py)
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = Engine()
    return _engine
