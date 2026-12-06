# Voyage AI — Multi-Agent Travel Planning Supervisor

Voyage AI is a Python-based multi-agent travel planning application built with **LangChain**, **LangGraph Supervisor (`langgraph-supervisor`)**, **Ollama**, **RapidAPI (Google Flights Live API)**, **Nuitée (LiteAPI v3.0)**, and **Streamlit**.

It connects two active domain specialist agents—**Flight Agent** and **Hotel Agent**—under a `create_supervisor` **Travel Supervisor**, alongside a clean Streamlit web interface that supports both direct agent searches and conversational multi-turn planning.

> **Project Status:** **Flight Agent**, **Hotel Agent**, and **Travel Supervisor** are active and operational. Optional secondary fallback APIs are implemented as empty placeholders ready for future URLs (`FLIGHT_FALLBACK_API_URL`, `HOTEL_FALLBACK_API_URL`), and **Budget Agent** remains planned for a future stage (`tools/budget_tools.py`).

---

## Table of Contents

- [Architecture & Request Flow](#architecture--request-flow)
- [Project Folder Structure](#project-folder-structure)
- [Environment Setup & Installation](#environment-setup--installation)
- [API & LLM Configuration](#api--llm-configuration)
- [Running & Using the Streamlit App](#running--using-the-streamlit-app)
- [Agents, Tools & Fallback Placeholders](#agents-tools--fallback-placeholders)
- [Running Tests](#running-tests)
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
├── app.py                              # Streamlit UI (agent selection, editable prompt, Search Now, Supervisor chat)
├── config.py                           # Dynamic .env accessors (RapidAPI, Nuitée, fallback URLs, lazy get_llm)
├── requirements.txt                    # Python dependencies (UTF-8)
├── .env.example                        # Template for environment variables
├── .gitignore                          # Git ignore rules (.env, .venv, __pycache__, etc.)
├── README.md                           # Project documentation
├── agents/
│   ├── flight_agent.py                 # FlightAgent + 5 LangChain @tool functions + lazy get_flight_agent()
│   └── hotel_agent.py                  # HotelAgent + @tool hotel_rates_search + lazy get_hotel_agent()
├── supervisor/
│   └── travel_supervisor.py            # LangGraph create_supervisor + InMemorySaver checkpointer + custom handoff tools
├── tools/
│   ├── __init__.py
│   ├── flight_tools.py                 # Google Flights API client (5 endpoints), validation, ranking, URL checks
│   └── hotel_tools.py                  # Nuitée LiteAPI v3.0 client (/v3.0/hotels/rates), tax/offer parsing & sorting
├── utils/
│   ├── __init__.py
│   ├── airports.py                     # Curated airports directory, country ISO mapping, hotel destination lookups
│   └── flight_cache.py                 # Streamlit 5-minute TTL cache wrapper (never caches API errors)
└── tests/
    ├── __init__.py
    ├── test_multi_agent_suite.py       # Offline tests for Hotel tools/processing, Supervisor routing/context, fallbacks, UI
    ├── test_unit_flight_suite.py       # Offline mocked tests for Flight tools, HTTP 429/errors, URL validation, caching, UI
    ├── test_cheapest_dates_links.py    # Offline tests for cheapest-dates link parsing & UI display
    ├── test_ollama.py                  # Live local Ollama connectivity check
    ├── test_flight_tools.py            # Live RapidAPI Flight Tools smoke test (uses quota)
    └── test_flight_agent.py            # Live Flight Agent smoke test (uses quota)
```

---

## Environment Setup & Installation

### 1. Create and activate a virtual environment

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

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Fill in `.env` (never commit `.env`):

```env
RAPIDAPI_KEY=your_rapidapi_key_here
NUITEE_API_KEY=your_nuitee_api_key_here
OLLAMA_MODEL=qwen2.5:7b
OLLAMA_BASE_URL=http://localhost:11434

# Optional secondary fallback API URLs (empty placeholders by default)
# FLIGHT_FALLBACK_API_URL=
# HOTEL_FALLBACK_API_URL=
```

---

## API & LLM Configuration

- **Google Flights Live API (`RAPIDAPI_KEY`):** Subscribe to `google-flights-live-api.p.rapidapi.com` on RapidAPI and set `RAPIDAPI_KEY`.
- **Nuitée Hotel API (`NUITEE_API_KEY`):** Uses `POST https://api.liteapi.travel/v3.0/hotels/rates` with the `X-API-Key` header. Supports Nuitée sandbox keys for testing and live keys for production.
- **Ollama (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`):** Optional local LLM execution via `langchain_ollama.ChatOllama` (`get_llm()`), instantiated lazily when using `get_flight_agent()` or `get_hotel_agent()`. Direct structured searches in `FlightAgent.search()`, `HotelAgent.search()`, `TravelSupervisor`, and `app.py` operate deterministically without blocking on Ollama.

---

## Running & Using the Streamlit App

```bash
streamlit run app.py
```

### Interface Workflow

1. **Select Agents:** Toggle **Flight Agent**, **Hotel Agent**, or **both** using the agent selection cards. Conditional form sections appear for only the selected agents.
2. **Two Execution Modes:**
   - **Search Now:**
     - Flight only selected → calls `FlightAgent.search(...)`
     - Hotel only selected → calls `HotelAgent.search(...)`
     - Both selected → runs `FlightAgent.search(...)` and `HotelAgent.search(...)`
   - **Unified Travel Supervisor Chat:** `generate_travel_prompt()` automatically drafts the prompt directly inside the chat composer (`chat_input_text`). Users can edit it freely without form updates overwriting manual edits, click **Send →** (`ask_supervisor(..., thread_id=...)`), or type follow-ups:
     - *"Find flights from Cairo to London on 2027-02-01"*
     - *"Also find a hotel near the city center"*
     - *"Make it cheaper"*

---

## Agents, Tools & Fallback Placeholders

| Component | Module | Integration / Endpoint | Notes |
| --- | --- | --- | --- |
| **Flight Agent** | `agents/flight_agent.py` | 5 RapidAPI Google Flights `/api/google_flights/.../v1` endpoints | One-way, Round-trip, Cheapest dates, Multi-airport one-way & round-trip; 5m TTL cache |
| **Hotel Agent** | `agents/hotel_agent.py` | `POST https://api.liteapi.travel/v3.0/hotels/rates` | Supports `cityName` + `countryCode`, `iataCode`, `hotelIds`, `aiSearch`, occupancies (`adults`, `children`), budget/rating/meal/refundable filters |
| **Travel Supervisor** | `supervisor/travel_supervisor.py` | LangGraph `create_supervisor` + `InMemorySaver` | Manages `flight_agent` and `hotel_agent` (`include_agent_name="inline"`) with custom task-scoped single & combined handoff tools, preserving multi-turn context per `thread_id` |
| **Flight Fallback** | `tools/flight_tools.py` | `fallback_flight_search()` (`FLIGHT_FALLBACK_API_URL`) | Empty placeholder unless URL configured; only runs on outages (HTTP 5xx/timeout/429) or empty primary results—never on 401/403 or invalid input |
| **Hotel Fallback** | `tools/hotel_tools.py` | `fallback_hotel_search()` (`HOTEL_FALLBACK_API_URL`) | Empty placeholder unless URL configured; only runs on outages or empty primary results—never on 401/403 or invalid input |

---

## Running Tests

### Offline Unit & Integration Suite (Mocked — No API Quota Consumed)

```bash
python -m unittest tests.test_multi_agent_suite tests.test_unit_flight_suite tests.test_cheapest_dates_links -v
```

### Live Smoke Scripts (Require Running Ollama and/or Valid Keys)

```bash
python -m tests.test_ollama
python -m tests.test_flight_tools
python -m tests.test_flight_agent
```

---

## Current Limitations

- **No bookings or payments:** Both Flight and Hotel integrations are strictly read-only rate/quote searches.
- **Fallback APIs are placeholders:** `FLIGHT_FALLBACK_API_URL` and `HOTEL_FALLBACK_API_URL` are unset by default; fallback calls return structured unconfigured status until a real secondary provider URL is supplied.
- **Budget Agent not implemented yet:** `tools/budget_tools.py` remains a placeholder for a future stage.
- **API quota & sandbox limits:** Live Google Flights searches depend on RapidAPI quota (`RAPIDAPI_KEY`), and Nuitée sandbox keys return test inventory/sandbox properties.
