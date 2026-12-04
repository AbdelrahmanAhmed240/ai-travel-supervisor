# Voyage AI — AI Travel Planning Supervisor

Voyage AI is a Python-based AI travel assistant built with **LangChain**, **Ollama**, **RapidAPI (Google Flights Live API)**, and **Streamlit**.

At its current development stage, the project implements a complete **Flight Search Specialist Agent** with five live flight search tools, deterministic Python-side flight ranking, and an interactive Streamlit web interface.

> **Project Status:** Only the **Flight Agent** is currently implemented and active. Placeholder files exist for future components (`hotel_agent.py`, `budget_agent.py`, `travel_supervisor.py`, `hotel_tools.py`, `budget_tools.py`), which are intentionally empty at this stage.

---

## Table of Contents

- [Project Overview & Objectives](#project-overview--objectives)
- [Current Architecture](#current-architecture)
- [Technologies & Libraries](#technologies--libraries)
- [Project Folder Structure](#project-folder-structure)
- [Environment Setup & Installation](#environment-setup--installation)
- [Ollama Setup & Model Configuration](#ollama-setup--model-configuration)
- [RapidAPI Configuration](#rapidapi-configuration)
- [Running the Streamlit Application](#running-the-streamlit-application)
- [Running Tests](#running-tests)
- [Flight Agent Capabilities](#flight-agent-capabilities)
- [Available Flight Search Tools](#available-flight-search-tools)
- [Current Limitations](#current-limitations)

---

## Project Overview & Objectives

The objective of Voyage AI is to provide a reliable, grounded AI assistant for searching and comparing real-time flight options without hallucinating prices, schedules, or availability.

Key design goals of the current implementation:

- **Real-time flight data:** All flight results come directly from the RapidAPI Google Flights Live API.
- **Deterministic ranking:** Price, duration, and stop-count comparisons are computed in Python (`rank_flight_results`) rather than left to LLM estimation.
- **Strict input validation:** Dates (`YYYY-MM-DD`), months (`YYYY-MM`), and 3-letter IATA airport codes are validated before external API calls are made.
- **Local LLM execution:** Uses **Ollama** (`ChatOllama`) so the language model runs locally without requiring external LLM API keys.
- **Accessible UI:** Provides a Streamlit interface with searchable airport dropdowns (displaying airport names, cities, countries, and IATA codes), multi-turn chat, and live tool execution tracking.

---

## Current Architecture

### System Architecture

```mermaid
flowchart LR
    User["User (Browser)"] --> UI["Streamlit Flight Search UI (app.py)"]
    UI --> Cache["5-Min TTL Cache (st.cache_data)"]
    Cache --> Tools["Flight Tools (tools/flight_tools.py)"]
    UI --> Services["Flight Processing Service (services/flight_processing.py)"]
    UI --> Core["Core Utilities (core/: validators, url_utils, errors)"]
    UI --> Airports["Airport Directory (utils/airports.py)"]
    Tools --> Core
    Tools --> RapidAPI["Google Flights Live API (RapidAPI)"]

    subgraph Future["Prepared Multi-Agent Extension Layer"]
        Supervisor["Future Travel Supervisor (supervisor/)"] -.-> Contracts["core/contracts.py (TravelAgent, AgentRegistry)"]
        FlightAgent["FlightAgent (agents/flight_agent.py)"] -.-> Contracts
        FlightAgent --> Tools
        FlightAgent --> Services
        FlightAgent -. lazy .-> LLM["Ollama LLM (config.get_llm)"]
    end
```

### Search & Results Flow

```mermaid
sequenceDiagram
    participant U as User
    participant S as Streamlit UI (app.py)
    participant C as TTL Cache (5 min)
    participant T as Flight Tools (tools/flight_tools.py)
    participant R as Google Flights Live API
    participant P as Services (services/flight_processing.py)

    U->>S: Select trip type, airports, dates, currency & click Search Flights
    S->>S: Validate airports & dates (core/validators)
    S->>C: Lookup cached search result
    alt Cache miss
        C->>T: Call search_oneway_flights / search_roundtrip_flights / search_cheapest_dates
        T->>R: POST /api/google_flights/.../v1
        R-->>T: Live JSON or HTTP error (e.g. 429)
        T-->>C: Sanitized error (not cached) or live payload (cached 5m)
    end
    C-->>S: Payload + cache hit status
    S->>P: Deduplicate, rank, & validate buy_link URLs (core/url_utils)
    P-->>S: Ranked flight results or normalized dates
    S-->>U: Render summary, highlights, flight cards, or safe error/429 notice
```

---

## Technologies & Libraries

| Category | Technology / Package | Purpose |
| --- | --- | --- |
| **Language** | Python 3.12+ | Core application runtime |
| **Frontend** | `streamlit` | Interactive Trip Builder, chat UI, and activity panel |
| **Agent Framework** | `langchain`, `langchain-core`, `langgraph` | Tool-calling Flight Agent (`langchain.agents.create_agent`) |
| **LLM Integration** | `langchain-ollama`, `ollama` | Local LLM inference via `ChatOllama` |
| **HTTP Client** | `requests` | RapidAPI POST requests and error handling |
| **Configuration** | `python-dotenv` | Loading `.env` environment variables |

---

## Project Folder Structure

```text
ai-travel-supervisor/
├── app.py                              # Streamlit flight search UI (TTL caching, sanitized errors, URL safety)
├── config.py                           # Environment loading & lazy get_llm() ChatOllama factory
├── requirements.txt                    # Pinned Python dependencies (UTF-8)
├── .env.example                        # Safe template for required environment variables
├── .gitignore                          # Git ignore rules (.env, .venv, __pycache__, etc.)
├── README.md                           # Project documentation
├── core/                               # Stdlib-only shared foundation for multi-agent extensibility
│   ├── __init__.py
│   ├── contracts.py                    # AgentCapability, AgentRequest, AgentResponse, TravelAgent, AgentRegistry
│   ├── errors.py                       # APIErrorCode, HTTP status classification (429/401/5xx), sanitization
│   ├── url_utils.py                    # Strict urlparse HTTP/HTTPS validation & booking URL extraction
│   └── validators.py                   # Unified date, month, IATA airport, and currency validators
├── services/                           # Pure domain logic decoupled from LLMs and UI
│   ├── __init__.py
│   └── flight_processing.py            # Deduplication, deterministic ranking, cheapest-dates normalization
├── agents/
│   ├── __init__.py
│   ├── flight_agent.py                 # FlightAgent (TravelAgent protocol), 5 @tool wrappers, lazy get_flight_agent()
│   ├── hotel_agent.py                  # Empty placeholder (not implemented)
│   └── budget_agent.py                 # Empty placeholder (not implemented)
├── tools/
│   ├── __init__.py
│   ├── flight_tools.py                 # Active RapidAPI Google Flights Live API client (5 search functions)
│   ├── hotel_tools.py                  # Empty placeholder (not implemented)
│   └── budget_tools.py                 # Empty placeholder (not implemented)
├── supervisor/
│   ├── __init__.py
│   └── travel_supervisor.py            # Empty placeholder (not implemented)
├── utils/
│   ├── __init__.py
│   ├── airports.py                     # Curated airport directory & IATA formatting for UI dropdowns
│   └── flight_cache.py                 # Streamlit 5-minute TTL cache wrapper (never caches errors)
└── tests/
    ├── __init__.py
    ├── test_unit_flight_suite.py       # Offline mocked unit tests (5 tools, 429, URLs, caching, contracts)
    ├── test_cheapest_dates_links.py    # Offline mocked tests for cheapest-dates booking link handling & UI
    ├── test_ollama.py                  # Live local Ollama connectivity check
    ├── test_flight_tools.py            # Live API smoke test for all 5 flight_tools functions
    └── test_flight_agent.py            # Live API smoke test + flight_agent import check
```

---

## Environment Setup & Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd ai-travel-supervisor
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and fill in your values:

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

`.env` variables:

```env
RAPIDAPI_KEY=your_rapidapi_key_here
OLLAMA_MODEL=llama3.2
OLLAMA_BASE_URL=http://localhost:11434
```

> Never commit your `.env` file or expose your `RAPIDAPI_KEY` in source control.

---

## Ollama Setup & Model Configuration

Voyage AI uses a local Ollama server via `langchain_ollama.ChatOllama`.

1. **Install Ollama** from [ollama.com](https://ollama.com/).
2. **Pull a tool-calling compatible model** (default in `config.py` is `llama3.2`):

   ```bash
   ollama pull llama3.2
   ```

3. **Start the Ollama server** (if not already running as a background service):

   ```bash
   ollama serve
   ```

4. **Verify configuration** in `.env`:
   - `OLLAMA_MODEL`: Model name pulled into Ollama (defaults to `llama3.2`).
   - `OLLAMA_BASE_URL`: Ollama server URL (defaults to `http://localhost:11434`).

---

## RapidAPI Configuration

Flight searches rely on the **Google Flights Live API** hosted on RapidAPI (`google-flights-live-api.p.rapidapi.com`).

1. Create an account at [RapidAPI](https://rapidapi.com/).
2. Subscribe to the **Google Flights Live API** (`google-flights-live-api.p.rapidapi.com`).
3. Copy your `x-rapidapi-key` and set it as `RAPIDAPI_KEY` in your local `.env` file.

---

## Running the Streamlit Application

With your virtual environment activated and Ollama running:

```bash
streamlit run app.py
```

Streamlit will start a local server (typically at `http://localhost:8501`).

### Using the Interface

- **Search flights:** Select a trip type (`One-way`, `Round-trip`, or `Cheapest dates`), pick origin and destination airports from the searchable dropdowns, choose dates or a travel month and currency, and click **Search Flights**.
- **Flight results:** View the search summary, **Cheapest** and **Shortest** option highlights, and deduplicated flight cards showing airline, route, departure/arrival times, return leg details (for round-trip), duration, stops, total price, and exact clickable booking links (`buy_link`). For **Cheapest dates**, view the cheapest date highlight and a price-sorted calendar table.

---

## Running Tests

### Offline Unit Tests (Mocked — No API Quota Required)

```bash
# Run all mocked unit tests (5 tools, HTTP 429 & sanitization, URL safety, ranking, TTL cache, contracts)
python -m unittest tests.test_unit_flight_suite tests.test_cheapest_dates_links -v
```

### Live Integration Scripts (Require Running Ollama and/or Valid `RAPIDAPI_KEY`)

```bash
# 1. Verify local Ollama connectivity (requires Ollama running with llama3.2)
python -m tests.test_ollama

# 2. Live API test for all 5 functions in tools/flight_tools.py (consumes RapidAPI quota)
python -m tests.test_flight_tools

# 3. Flight Agent import check + live API test for all 5 flight tools (consumes RapidAPI quota)
python -m tests.test_flight_agent
```

---

## Flight Agent Capabilities

Implemented in `agents/flight_agent.py`:

- **Tool selection:** Chooses among five specialized flight tools based on whether the user wants a one-way flight, round-trip flight, flexible cheapest-dates lookup, or multi-airport comparison.
- **Missing-information guardrails:** Validates dates (`YYYY-MM-DD`), months (`YYYY-MM`), passenger counts, and 3-letter IATA airport codes before calling the API; asks the user for missing details instead of guessing.
- **Deterministic deduplication & ranking (`deduplicate_flights`, `rank_flight_results`):** Removes duplicate flight entries and computes `cheapest_flight`, `shortest_flight`, `direct_flights_available`, and `top_options` (sorted by price, then duration, then stops) in Python for both the Flight Agent and the Streamlit UI.
- **Grounded responses:** System prompt instructs the agent never to invent airlines, prices, times, stops, or booking links, and to remind users that quotes are estimates and no ticket has been booked.

---

## Available Flight Search Tools

| # | LangChain Tool (`agents/flight_agent.py`) | Underlying Function (`tools/flight_tools.py`) | RapidAPI Endpoint | Key Parameters |
| --- | --- | --- | --- | --- |
| 1 | `one_way_flight_search` | `search_oneway_flights` | `/api/google_flights/oneway/v1` | `departure_date`, `from_airport`, `to_airport`, `currency` |
| 2 | `round_trip_flight_search` | `search_roundtrip_flights` | `/api/google_flights/roundtrip/v1` | `departure_date`, `return_date`, `from_airport`, `to_airport`, `currency` |
| 3 | `cheapest_flight_dates` | `search_cheapest_dates` | `/api/google_flights/cheapest_dates/v1` | `from_airport`, `to_airport`, `month`, `currency`, `adults` |
| 4 | `one_way_multi_airport_search` | `search_oneway_multi_airport` | `/api/google_flights/oneway_multi_airport/v1` | `departure_date`, `from_airport` (list), `to_airport` (list), `currency` |
| 5 | `round_trip_multi_airport_search` | `search_roundtrip_multi_airport` | `/api/google_flights/roundtrip_multi_airport/v1` | `departure_date`, `return_date`, `from_airport` (list), `to_airport` (list), `currency` |

---

## Current Limitations

- **Single active agent:** Only the Flight Agent is implemented. Hotel search, budget estimation, and multi-agent supervisor orchestration are not implemented yet.
- **No booking or payments:** The agent searches and compares flight quotes only; it cannot reserve seats or process payments.
- **Live external dependencies:** Full functionality requires a running local Ollama instance and a valid RapidAPI subscription key with available quota.
- **Quote accuracy:** Returned flight prices and cheapest-date calendar fares are estimates/quotes from the external API and must be confirmed on the provider's booking page.
- **Airport dropdown scope:** The search form includes a curated list of 66 major international and regional airports; additional IATA codes can be added in `utils/airports.py`.
- **Test suite nature:** The existing test scripts in `tests/` are live integration scripts rather than isolated mocked unit tests, so they require active Ollama and RapidAPI access to pass.
