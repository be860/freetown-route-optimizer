import json
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET

from .engine import get_engine, ROUTES, COORDS, EDGES, EDGE_GEOMETRY, TIME_BANDS, DAY_TYPES, MODES


def index(request):
    nodes = sorted(COORDS.keys())
    # (lat, lon) tuples -> [lat, lon] lists for Leaflet
    coords_json = json.dumps({name: list(latlon) for name, latlon in COORDS.items()})
    # Real road-snapped geometry for every corridor in the network, so the
    # map can render the full network (not just the selected route) using
    # actual road paths instead of straight lines between nodes.
    network_edges_json = json.dumps([
        {"u": u, "v": v, "geometry": EDGE_GEOMETRY[(u, v)]} for u, v, _ in EDGES
    ])
    context = {
        "nodes": nodes,
        "time_bands": TIME_BANDS,
        "day_types": DAY_TYPES,
        "modes": MODES,
        "routes": ROUTES,
        "coords_json": coords_json,
        "network_edges_json": network_edges_json,
    }
    return render(request, "core/index.html", context)


@require_GET
def api_route(request):
    origin = request.GET.get("origin", "Waterloo")
    destination = request.GET.get("destination", "Freetown CBD")
    time_band = request.GET.get("time_band", "morning_peak")
    day_type = request.GET.get("day_type", "weekday")
    mode = request.GET.get("mode", "poda-poda")

    engine = get_engine()

    if origin == destination:
        return JsonResponse({"error": "Origin and destination must differ."}, status=400)

    try:
        result = engine.optimise(origin, destination, time_band, day_type, mode)
    except Exception as exc:  # e.g. no path between the chosen nodes
        return JsonResponse({"error": str(exc)}, status=400)

    return JsonResponse(result)
