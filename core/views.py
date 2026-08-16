import json
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET

from .engine import get_engine, ROUTES, COORDS, TIME_BANDS, DAY_TYPES, MODES


def index(request):
    nodes = sorted(COORDS.keys())
    # (lat, lon) tuples -> [lat, lon] lists for Leaflet
    coords_json = json.dumps({name: list(latlon) for name, latlon in COORDS.items()})
    context = {
        "nodes": nodes,
        "time_bands": TIME_BANDS,
        "day_types": DAY_TYPES,
        "modes": MODES,
        "routes": ROUTES,
        "coords_json": coords_json,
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
