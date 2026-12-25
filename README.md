# RaceIntel360

A comprehensive F1 racing data analytics platform built with FastAPI and FastF1. Collect, store, and analyze Formula 1 race data with ease.

## Features

- **Data Collection**: Automated F1 data fetching using FastF1 library
- **RESTful API**: FastAPI-based backend with comprehensive endpoints
- **PostgreSQL Database**: Robust data storage with optimized schema
- **Analytics**: Built-in analytics and comparison tools
- **Real-time Updates**: Support for incremental data updates

## Project Structure

```
raceintel360/
├── data_pipeline/        # Data collection scripts
│   ├── fetch_f1_data.py  # Script to fetch and populate the database
│   └── requirements.txt  # Python dependencies (FastF1, pandas, etc.)
├── api/                  # FastAPI application
│   ├── main.py           # FastAPI app definition
│   ├── models.py         # Pydantic models and/or DB ORM models
│   ├── database.py       # Database connection management
│   ├── routes/           # API route definitions (split by domain)
│   │   ├── races.py      # Race-related endpoints
│   │   ├── drivers.py    # Driver-related endpoints
│   │   ├── laps.py       # Lap data endpoints
│   │   └── analytics.py  # Analytics endpoints
│   └── requirements.txt  # Dependencies (FastAPI, uvicorn, asyncpg, etc.)
├── config/               # Configuration files
│   ├── config.example.env # Example environment variables
│   └── db_setup.sql      # SQL script to create tables
├── scripts/              # Utility scripts
│   ├── install.sh        # Bash script to install packages
│   └── run_server.sh     # Script to start the FastAPI server
└── README.md             # This file
```

## Prerequisites

- Python 3.8 or higher
- PostgreSQL 12 or higher
- pip package manager
- Bash shell (for running scripts)

## Installation

### Quick Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd raceintel360
```

2. Run the installation script:
```bash
chmod +x scripts/install.sh
./scripts/install.sh
```

3. Set up the database:
```bash
# Create database
createdb raceintel360

# Or using psql:
# psql -U postgres
# CREATE DATABASE raceintel360;
# \q

# Run setup script
psql raceintel360 -f config/db_setup.sql
```

4. Configure environment variables:
```bash
cp config/config.example.env config/config.env
# Edit config/config.env with your database credentials
```

5. Activate virtual environment:
```bash
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Manual Installation

If you prefer to install manually:

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r data_pipeline/requirements.txt
pip install -r api/requirements.txt

# Set up database (same as above)
```

## Usage

### Running the Data Pipeline

Fetch and populate F1 data:

```bash
# Activate virtual environment first
source venv/bin/activate

# Run the data pipeline
python data_pipeline/fetch_f1_data.py
```

You can modify `fetch_f1_data.py` to:
- Fetch specific years/seasons
- Include telemetry data
- Update incremental data

Example usage in Python:
```python
from data_pipeline.fetch_f1_data import F1DataPipeline
import asyncio

async def main():
    pipeline = F1DataPipeline()
    await pipeline.connect()
    
    # Fetch recent seasons
    await pipeline.fetch_recent_seasons([2024], include_telemetry=False)
    
    # Or fetch specific sessions
    await pipeline.fetch_and_store_session_data(2024, 'Monaco', 'R')
    
    await pipeline.close()

asyncio.run(main())
```

### Starting the API Server

**Option 1: Using the script**
```bash
chmod +x scripts/run_server.sh
./scripts/run_server.sh
```

**Option 2: Using uvicorn directly**
```bash
source venv/bin/activate
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

**Option 3: Using Python**
```bash
source venv/bin/activate
python -m api.main
```

The API will be available at:
- **Base URL**: http://localhost:8000
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## API Endpoints

### Health Check
- `GET /` - API information
- `GET /health` - Health check with database status

### Races
- `GET /api/v1/races` - List races with filters (year, country)
- `GET /api/v1/races/{race_id}` - Get race by ID
- `GET /api/v1/races/{race_id}/summary` - Get race summary with driver stats

### Drivers
- `GET /api/v1/drivers` - List all drivers
- `GET /api/v1/drivers/{driver_name}/stats` - Get driver statistics

### Laps
- `GET /api/v1/laps` - List laps with filters
- `GET /api/v1/laps/{lap_id}` - Get lap by ID
- `GET /api/v1/laps/race/{race_id}/fastest` - Get fastest laps per driver

### Analytics
- `GET /api/v1/analytics/driver-comparison` - Compare two drivers
- `GET /api/v1/analytics/circuit-performance` - Get circuit statistics
- `GET /api/v1/analytics/season-summary` - Get season summary

## Example API Calls

```bash
# Get all races from 2024
curl http://localhost:8000/api/v1/races?year=2024

# Get race summary
curl http://localhost:8000/api/v1/races/1/summary

# Compare two drivers
curl "http://localhost:8000/api/v1/analytics/driver-comparison?driver_1=VER&driver_2=HAM"

# Get season summary
curl http://localhost:8000/api/v1/analytics/season-summary?year=2024

# Get circuit performance
curl "http://localhost:8000/api/v1/analytics/circuit-performance?location=Monaco"
```

## Strategy Model

The strategy endpoints run on a lap-time model trained from `data/lap_model_dataset.csv`.
The trained files are committed in `models/`, so the API works without retraining.

**How it works** (`strategy/lap_model.py`): predicted lap time = base pace + tyre & fuel effect.

- **Tyre & fuel model** (`models/tyre_model.json`): a fixed-effects regression fitted on laps
  *within* each race and driver (2022+ regulations). It estimates fuel effect, each dry
  compound's pace offset and degradation per lap, with per-track adjustments shrunk toward
  the global values. Current global estimates: fuel ≈ 0.044 s per lap of fuel; vs HARD, SOFT
  ≈ −0.64 s and MEDIUM ≈ −0.13 s; degradation S 0.068 / M 0.035 / H 0.026 s per lap.
- **Base pace model** (`models/lap_time_model.pkl`): gradient boosting on year, track, driver
  and position.

Training data is cleaned first: duplicate laps, lap 1, in/out laps, safety-car/slow laps and
wet races are removed.

**Accuracy** (5-fold cross-validation holding out whole races):

| Metric | Model | Baseline |
|---|---|---|
| Lap-to-lap error within a race (what strategy depends on) | 0.66 s | 0.91 s (constant per race) |
| Absolute lap time on an unseen race | 3.55 s | 3.81 s (track median) |

Absolute pace for a new race depends on weather and car development, which the data does not
include, so treat total race times as estimates and **compare strategies by their gaps**.

**Limitations:** dry compounds only; no safety cars, traffic or undercuts; tyres are assumed
new at each stop; pit loss is a single number you supply (`pit_loss_s`, ≈18–30 s by track).

**Endpoints**

| Endpoint | Purpose |
|---|---|
| `POST /strategy/simulate` | Compare your strategies; returns totals, gaps, pit laps, lap-by-lap times |
| `POST /strategy/optimize` | Search every 1–3 stop strategy and return the fastest compound sequences with their best pit laps |
| `GET /strategy/tyre-degradation` | Predicted lap time vs tyre age per compound at a track, plus offsets and degradation rates |
| `GET /model/info` | Training metrics, covered tracks/drivers, per-track tyre estimates |

```bash
curl -X POST localhost:8000/strategy/optimize -H "content-type: application/json" \
  -d '{"year": 2023, "race_name": "Bahrain Grand Prix", "driver_code": "VER", "total_laps": 57}'
```

**Retrain** after updating the dataset (about 30 s), then run the tests:

```bash
python scripts/train_model.py
python -m pytest tests
```

Train with the same scikit-learn version the server uses (pinned in `requirements.txt`),
otherwise the saved model may not load.

## Race Replay (what-if strategy)

Replay real races from 2019–2023 and estimate how a driver would have finished on a
different strategy. `data_pipeline/build_replay_data.py` extracts every race in the
FastF1 cache (`cache/`) offline into `data/race_replay_laps.csv.gz` and
`data/race_replay_meta.json` (classification, safety-car/VSC laps, pit loss measured
from each race's green-flag stops).

**How a what-if is calculated** (`strategy/race_replay.py`): the driver's real elapsed
time at every lap is the baseline. The model only adds the *difference* the alternative
makes: tyre compound and wear (from the tyre model), and the cost of the stops. A stop
made when a safety car is already out on the in-lap costs half a green-flag stop (60%
under a VSC), and tyre pace doesn't count on neutralised laps. Choosing the strategy the
team actually ran reproduces the real result exactly. Not modelled: traffic, track
position, other teams reacting. Wet races are excluded.

| Endpoint | Purpose |
|---|---|
| `GET /replay/races` | Races with safety-car laps and measured pit loss |
| `GET /replay/races/{race_key}` | Classification, every driver's real strategy and lap-by-lap elapsed time |
| `POST /replay/what-if` | A driver's finish time and position on your strategy, optionally against a rival |
| `GET /replay/races/{race_key}/best-call?driver=PER` | The model's best strategy for that driver, with (`hindsight=true`) or without knowing when the safety cars came out |

```bash
curl -X POST localhost:8000/replay/what-if -H "content-type: application/json" \
  -d '{"race_key": "2022-saudi-arabian-grand-prix", "driver_code": "PER", "rival_code": "VER",
       "stints": [{"compound": "SOFT", "laps": 20}, {"compound": "MEDIUM", "laps": 30}]}'
```

## Configuration

Edit `config/config.env` to configure:

- **Database**: Connection string and credentials
- **API**: Host, port, and CORS origins
- **FastF1**: Cache directory and settings
- **Environment**: Debug mode and log level

## Database Schema

### Tables

- **races**: Race event information
  - race_id, year, round, country, location, date, race_name, circuit_name, etc.

- **laps**: Lap-by-lap data
  - lap_id, race_id, driver_number, driver, lap_number, lap_time, sectors, compounds, etc.

### Views

- **race_summary**: Aggregated race statistics
- **driver_race_stats**: Driver performance per race

## Development

### Running Tests

```bash
# Install test dependencies
pip install pytest pytest-asyncio httpx

# Run tests
pytest
```

### Code Style

```bash
# Install linting tools
pip install black flake8 mypy

# Format code
black .

# Lint code
flake8 .

# Type checking
mypy .
```

### Adding New Endpoints

1. Create route file in `api/routes/` if needed
2. Add Pydantic models to `api/models.py`
3. Register router in `api/main.py`
4. Update this README with new endpoints

## Troubleshooting

### Database Connection Issues

- Verify PostgreSQL is running: `pg_isready`
- Check credentials in `config/config.env`
- Ensure database exists: `psql -l | grep raceintel360`

### Data Fetching Issues

- Check internet connection
- Verify FastF1 cache directory permissions
- Check for API rate limits

### Import Errors

- Ensure virtual environment is activated
- Reinstall dependencies: `pip install -r requirements.txt`
- Check Python version: `python3 --version`

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request



## Acknowledgments

- [FastF1](https://github.com/theOehrly/Fast-F1) for F1 data access
- [FastAPI](https://fastapi.tiangolo.com/) for the web framework
- Formula 1 data providers

## Support

For issues and questions:
- Open an issue on GitHub
- Check existing documentation
- Review code comments

---

**RaceIntel360** - Drive your F1 data analysis forward! 🏎️📊

