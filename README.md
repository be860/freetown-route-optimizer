# Freetown Route Optimiser — Prototype Demo

This is the working prototype described in Chapters Three and Four of the
dissertation *"AI-Powered Public Transportation Route Optimization for
Freetown."* It is a real, runnable Django application: the demand-prediction
model (Random Forest) is trained live from the sample dataset when the app
starts, and the route-optimisation endpoint runs actual Dijkstra and A*
searches via NetworkX on every request. Nothing here is a static mockup —
every number the interface shows is computed on demand.

## What's included

```
freetown_route_optimizer/
├── manage.py
├── requirements.txt
├── config/                  Django project settings/urls
├── core/
│   ├── engine.py            Demand-prediction + route-optimisation engine
│   ├── views.py             index page + /api/route endpoint
│   ├── urls.py
│   └── templates/core/index.html   Web interface (HTML/CSS/JS)
└── data/
    └── sample_demand_dataset.csv   600-record sample dataset (Chapter 4)
```

## Requirements

- Python 3.10+
- pip

## Setup and run

```bash
cd freetown_route_optimizer
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

python manage.py migrate
python manage.py runserver
```

Then open **http://127.0.0.1:8000/** in your browser.

## How it works

1. On first request, `core/engine.py` loads `data/sample_demand_dataset.csv`
   and trains a `RandomForestRegressor` (scikit-learn), exactly as in the
   dissertation's `prototype.py` (Chapter Four / Appendix A).
2. Selecting an origin, destination, time band, day type, and mode in the
   browser and clicking **Find Optimal Route** sends a request to
   `/api/route`.
3. The view predicts a demand level for the relevant route/time context,
   uses it to weight the road-network graph (same 5-corridor network as
   Chapter Four, Figure 4.1), and runs both Dijkstra's algorithm and A*
   search via NetworkX.
4. The JSON response (predicted demand, recommended route, both algorithms'
   distance and computation time) is rendered back into the page.

## Notes on scope

This remains a **proof-of-concept**, consistent with Section 1.6 of the
dissertation:

- The dataset is a programmatically generated sample, not real Freetown
  ridership data (see Chapter Four, Section 4.3 and 4.8 for the reasoning).
- The network covers 5 representative corridors, not the full city.
- It is intended to run locally for demonstration/marking purposes, not to
  be deployed for public use.

## Quick API test (without the browser)

```bash
curl "http://127.0.0.1:8000/api/route?origin=Waterloo&destination=Freetown%20CBD&time_band=morning_peak&day_type=weekday&mode=poda-poda"
```

Returns JSON with `predicted_demand`, `dijkstra_path`, `astar_path`, and
timing information.
