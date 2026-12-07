import ipaddress
import logging
import os
from datetime import date, timedelta
from urllib.parse import parse_qs, urlparse
import requests
from dotenv import load_dotenv
from config import get_serpapi_key

load_dotenv()

logger = logging.getLogger(__name__)

RAPIDAPI_HOST = "google-flights-live-api.p.rapidapi.com"
BASE_URL = f"https://{RAPIDAPI_HOST}"
SERPAPI_URL = "https://serpapi.com/search.json"

ONEWAY = "/api/google_flights/oneway/v1"
ROUNDTRIP = "/api/google_flights/roundtrip/v1"
CHEAPEST_DATES = "/api/google_flights/cheapest_dates/v1"
ONEWAY_MULTI = "/api/google_flights/oneway_multi_airport/v1"
ROUNDTRIP_MULTI = "/api/google_flights/roundtrip_multi_airport/v1"

_CLASS_MAP = {"economy": 1, "premium economy": 2, "business": 3, "first": 4}
_STATUS_MAP = {
    429: ("RATE_LIMITED", "Flight search rate limit or quota reached. Please try again later."),
    401: ("AUTH_ERROR", "Flight API authentication failed. Verify RAPIDAPI_KEY."),
    403: ("AUTH_ERROR", "Flight API authentication failed. Verify RAPIDAPI_KEY."),
    400: ("BAD_REQUEST", "Flight search request rejected due to invalid parameters."),
    404: ("NOT_FOUND", "Flight search endpoint not found."),
}
_URL_KEYS = ("buy_link", "booking_url", "booking_link", "deep_link", "share_url", "google_flights_url", "url", "link")


def _num(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _validate_date(value, name):
    try:
        cleaned = value.strip() if isinstance(value, str) else ""
        if len(cleaned) == 10 and date.fromisoformat(cleaned) >= date.today():
            return cleaned
    except ValueError:
        pass
    raise ValueError(f"{name} must be a valid future YYYY-MM-DD date.")


def validate_date_range(
    start_date, end_date, *, start_field="departure_date", end_field="return_date", allow_equal=False
):
    start = _validate_date(start_date, start_field)
    end = _validate_date(end_date, end_field)
    if (end < start) if allow_equal else (end <= start):
        raise ValueError(f"{end_field} must be after {start_field}.")
    return start, end


def _validate_month(value):
    cleaned = value.strip() if isinstance(value, str) else ""
    try:
        parsed = date.fromisoformat(f"{cleaned}-01")
    except ValueError as err:
        raise ValueError("month must use YYYY-MM format, e.g. 2027-01.") from err
    if parsed.strftime("%Y-%m") != cleaned or parsed < date.today().replace(day=1):
        raise ValueError("month must be a valid current or future YYYY-MM month.")
    return cleaned


def _validate_airports(value, name):
    airports = value if isinstance(value, list) else [value]
    if not airports or not all(
        isinstance(c, str) and len(c.strip()) == 3 and c.strip().isalpha() for c in airports
    ):
        raise ValueError(f"{name} must contain valid 3-letter airport codes.")
    cleaned = [c.strip().upper() for c in airports]
    return cleaned if isinstance(value, list) else cleaned[0]


def normalize_currency(currency):
    if isinstance(currency, str):
        code = currency.strip().upper()
        if len(code) == 3 and code.isalpha():
            return code
    raise ValueError(f"Invalid currency code: '{currency}'. Provide a 3-letter ISO code like USD or EGP.")


def _payload(**kwargs):
    kwargs.pop("correlation_id", None)
    data = {k: v for k, v in kwargs.items() if v is not None}
    if "max_price" in data and (_num(data["max_price"]) is None or _num(data["max_price"]) <= 0):
        data.pop("max_price")
    if "currency" in data:
        data["currency"] = normalize_currency(data["currency"])
    return data


def _headers():
    key = (os.getenv("RAPIDAPI_KEY") or "").strip()
    if not key:
        raise ValueError("RAPIDAPI_KEY is missing. Add it to your .env file.")
    return {"x-rapidapi-key": key, "x-rapidapi-host": RAPIDAPI_HOST, "Content-Type": "application/json"}


def _send_primary_request(endpoint, payload):
    try:
        response = requests.post(BASE_URL + endpoint, headers=_headers(), json=payload, timeout=25)
        response.raise_for_status()
        logger.info("Flight API succeeded provider=rapidapi endpoint=%s", endpoint)
        return response.json()
    except ValueError as err:
        return {"error": str(err), "error_code": "INVALID_RESPONSE"}
    except requests.exceptions.Timeout:
        return {"error": "Flight API request timed out.", "error_code": "TIMEOUT"}
    except requests.exceptions.HTTPError as err:
        resp = err.response
        status = resp.status_code if resp is not None else None
        code, msg = _STATUS_MAP.get(status, ("UPSTREAM_ERROR", "Flight API returned an HTTP error."))
        res = {"error": msg, "error_code": code}
        if status is not None:
            res["status_code"] = status
        return res
    except requests.exceptions.RequestException as err:
        return {"error": f"Flight API connection failed: {err}", "error_code": "CONNECTION_ERROR"}


def _fmt_duration(minutes):
    val = _num(minutes)
    if val is None or val <= 0:
        return "N/A"
    hrs, mins = divmod(int(round(val)), 60)
    if hrs and mins:
        return f"{hrs} hr {mins} min"
    return f"{hrs} hr" if hrs else f"{mins} min"


def _search_serpapi(endpoint, payload):
    api_key = get_serpapi_key("FLIGHT_FALLBACK_URL")
    if not api_key:
        return {"error": "SerpApi fallback is not configured.", "error_code": "FALLBACK_NOT_CONFIGURED"}

    dep = ",".join(payload["from_airport"]) if isinstance(payload["from_airport"], list) else payload["from_airport"]
    arr = ",".join(payload["to_airport"]) if isinstance(payload["to_airport"], list) else payload["to_airport"]
    is_calendar = endpoint == CHEAPEST_DATES
    is_roundtrip = endpoint in (ROUNDTRIP, ROUNDTRIP_MULTI)
    currency = payload.get("currency", "USD")

    if is_calendar:
        month = payload.get("month")
        start_date = (
            date.fromisoformat(f"{month}-01")
            if month
            else date.fromisoformat(payload.get("departure_date_from", (date.today() + timedelta(days=7)).isoformat()))
        )
        outbound_dt = max(start_date, date.today())
        params = {
            "engine": "google_flights_calendar",
            "departure_id": dep,
            "arrival_id": arr,
            "type": "1" if payload.get("nights") else "2",
            "outbound_date": outbound_dt.isoformat(),
        }
        if payload.get("nights"):
            params["return_date"] = (outbound_dt + timedelta(days=int(payload["nights"]))).isoformat()
    else:
        params = {
            "engine": "google_flights",
            "departure_id": dep,
            "arrival_id": arr,
            "type": "1" if is_roundtrip else "2",
            "outbound_date": payload["departure_date"],
        }
        if is_roundtrip:
            params["return_date"] = payload["return_date"]
        tclass = str(payload.get("travel_class") or "").strip().lower()
        if tclass in _CLASS_MAP:
            params["travel_class"] = _CLASS_MAP[tclass]
        max_stops = payload.get("max_stops")
        if isinstance(max_stops, int) and 0 <= max_stops <= 2:
            params["stops"] = max_stops + 1
        if payload.get("max_price") is not None and int(payload["max_price"]) > 0:
            params["max_price"] = int(payload["max_price"])

    params.update({"api_key": api_key, "currency": currency, "hl": "en"})
    if payload.get("adults"):
        params["adults"] = int(payload["adults"])

    try:
        response = requests.get(SERPAPI_URL, params=params, timeout=25)
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as err:
        return {"error": f"SerpApi request failed: {err}", "error_code": "FALLBACK_ERROR"}

    if not isinstance(data, dict) or data.get("error"):
        msg = data.get("error") if isinstance(data, dict) else "Invalid response"
        return {"error": f"SerpApi flights error: {msg}", "error_code": "FALLBACK_ERROR"}

    search_url = extract_booking_url(data.get("search_metadata") or {})
    if is_calendar:
        prices = [p for p in data.get("prices", []) if isinstance(p, dict) and _num(p.get("price")) is not None]
        if payload.get("month"):
            prefix = payload["month"]
            in_month = [p for p in prices if str(p.get("outbound_date") or "").startswith(prefix)]
            if in_month:
                prices = in_month
        dates = [
            {
                "departure_date": item.get("outbound_date"),
                "return_date": item.get("return_date"),
                "price": item.get("price"),
                "buy_link": search_url,
            }
            for item in prices
        ]
        return {"provider": "serpapi", "currency": currency, "nights": payload.get("nights"), "dates": dates, "dates_searched": len(dates)}

    results = []
    for item in data.get("best_flights", []) + data.get("other_flights", []):
        legs = item.get("flights", [])
        price_val = _num(item.get("price"))
        if not legs or price_val is None:
            continue
        first, last = legs[0], legs[-1]
        airlines = " / ".join(dict.fromkeys(leg.get("airline") for leg in legs if leg.get("airline"))) or "Unknown airline"
        flight_nums = " / ".join(str(leg.get("flight_number")) for leg in legs if leg.get("flight_number"))
        mins = _num(item.get("total_duration"))
        dur_secs = int(mins * 60) if mins is not None else None
        dur_text = _fmt_duration(mins)
        stops = len(item.get("layovers", [])) if isinstance(item.get("layovers"), list) else max(0, len(legs) - 1)
        dep_time = first.get("departure_airport", {}).get("time") or ""
        arr_time = last.get("arrival_airport", {}).get("time") or ""
        price_str = f"{currency} {int(price_val) if price_val.is_integer() else round(price_val, 2)}"
        link = extract_booking_url(item) or search_url

        rec = {
            "provider": "serpapi",
            "from_airport": first.get("departure_airport", {}).get("id") or dep,
            "to_airport": last.get("arrival_airport", {}).get("id") or arr,
            "currency": currency,
            "flight_number": flight_nums or None,
            "booking_token": item.get("booking_token"),
            "departure_token": item.get("departure_token"),
            "buy_link": link,
        }
        if is_roundtrip:
            rec.update({
                "total_price": price_str,
                "total_price_as_number": price_val,
                "total_duration_seconds": dur_secs,
                "total_stops": stops,
                "departure_flight_airline": airlines,
                "departure_flight_departure_description": dep_time,
                "departure_flight_arrival_description": arr_time,
                "departure_flight_duration": dur_text,
                "departure_flight_stops": stops,
            })
        else:
            rec.update({
                "airline": airlines,
                "price": price_str,
                "price_as_number": price_val,
                "duration": dur_text,
                "duration_seconds": dur_secs,
                "stops": stops,
                "departure_description": dep_time,
                "arrival_description": arr_time,
            })
        results.append(rec)
    return results


def _fallback_flight_search(endpoint, payload):
    fb_url = (os.getenv("FLIGHT_FALLBACK_URL") or "").strip()
    if fb_url.lower().startswith(("http://", "https://")):
        headers = {"Content-Type": "application/json"}
        fb_key = (os.getenv("FLIGHT_FALLBACK_KEY") or "").strip()
        if fb_key:
            headers["X-API-Key"] = fb_key
        try:
            resp = requests.post(fb_url.rstrip("/") + endpoint, headers=headers, json=payload, timeout=25)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as err:
            return {"error": f"Custom flight fallback failed: {err}", "error_code": "FALLBACK_ERROR"}
    return _search_serpapi(endpoint, payload)


def _send_flight_request(endpoint, payload):
    primary = _send_primary_request(endpoint, payload)
    if isinstance(primary, dict) and primary.get("error"):
        if primary.get("status_code") in (400, 401, 403):
            return primary
    elif primary:
        return primary

    fallback = _fallback_flight_search(endpoint, payload)
    if isinstance(fallback, dict) and fallback.get("error"):
        if fallback.get("error_code") == "FALLBACK_NOT_CONFIGURED" and isinstance(primary, dict) and primary.get("error"):
            return {**primary, "fallback_note": fallback["error"]}
        return {
            "error": "Both flight providers failed.",
            "error_code": "ALL_PROVIDERS_FAILED",
            "primary_error": primary.get("error") if isinstance(primary, dict) else None,
            "fallback_error": fallback["error"],
        }
    if not fallback or (isinstance(fallback, dict) and not fallback.get("dates")):
        return {"error": "No flight results were found from either provider.", "error_code": "NO_RESULTS"}

    logger.info("Flight search served by fallback provider=serpapi endpoint=%s", endpoint)
    return fallback


def search_oneway_flights(departure_date, from_airport, to_airport, **filters):
    payload = _payload(
        departure_date=_validate_date(departure_date, "departure_date"),
        from_airport=_validate_airports(from_airport, "from_airport"),
        to_airport=_validate_airports(to_airport, "to_airport"),
        **filters,
    )
    return _send_flight_request(ONEWAY, payload)


def search_roundtrip_flights(departure_date, return_date, from_airport, to_airport, **filters):
    dep, ret = validate_date_range(departure_date, return_date)
    payload = _payload(
        departure_date=dep,
        return_date=ret,
        from_airport=_validate_airports(from_airport, "from_airport"),
        to_airport=_validate_airports(to_airport, "to_airport"),
        **filters,
    )
    return _send_flight_request(ROUNDTRIP, payload)


def search_cheapest_dates(from_airport, to_airport, **filters):
    if filters.get("month"):
        filters["month"] = _validate_month(filters["month"])
    if filters.get("departure_date_from") and filters.get("departure_date_to"):
        filters["departure_date_from"], filters["departure_date_to"] = validate_date_range(
            filters["departure_date_from"], filters["departure_date_to"],
            start_field="departure_date_from", end_field="departure_date_to", allow_equal=True,
        )
    payload = _payload(
        from_airport=_validate_airports(from_airport, "from_airport"),
        to_airport=_validate_airports(to_airport, "to_airport"),
        **filters,
    )
    return _send_flight_request(CHEAPEST_DATES, payload)


def search_oneway_multi_airport(departure_date, from_airport, to_airport, **filters):
    payload = _payload(
        departure_date=_validate_date(departure_date, "departure_date"),
        from_airport=_validate_airports(from_airport, "from_airport"),
        to_airport=_validate_airports(to_airport, "to_airport"),
        **filters,
    )
    return _send_flight_request(ONEWAY_MULTI, payload)


def search_roundtrip_multi_airport(departure_date, return_date, from_airport, to_airport, **filters):
    dep, ret = validate_date_range(departure_date, return_date)
    payload = _payload(
        departure_date=dep,
        return_date=ret,
        from_airport=_validate_airports(from_airport, "from_airport"),
        to_airport=_validate_airports(to_airport, "to_airport"),
        **filters,
    )
    return _send_flight_request(ROUNDTRIP_MULTI, payload)


# ---------------------------------------------------------------------------
# URL safety & result normalization helpers (used by app.py, tools/hotel_tools.py)
# ---------------------------------------------------------------------------
def is_valid_http_url(url):
    if not isinstance(url, str):
        return False
    candidate = url.strip()
    if not candidate or any(ch.isspace() for ch in candidate):
        return False
    try:
        parsed = urlparse(candidate)
        host = (parsed.hostname or "").strip().lower().rstrip(".")
    except ValueError:
        return False
    if parsed.scheme.lower() not in {"http", "https"} or parsed.username is not None or parsed.password is not None:
        return False
    if not host or host in {"localhost", "localhost.localdomain"} or ".." in host:
        return False
    try:
        ip = ipaddress.ip_address(host)
        return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified)
    except ValueError:
        return "." in host and all(host.split("."))


def _collect_urls(record, depth=0):
    if depth > 4:
        return []
    urls = []
    if isinstance(record, dict):
        urls.extend(v.strip() for k in _URL_KEYS if isinstance((v := record.get(k)), str) and v.strip())
        for v in record.values():
            if isinstance(v, (dict, list)):
                urls.extend(_collect_urls(v, depth + 1))
    elif isinstance(record, list):
        for item in record:
            if isinstance(item, (dict, list)):
                urls.extend(_collect_urls(item, depth + 1))
    return urls


def extract_booking_url(record):
    http_urls = []
    for url in _collect_urls(record):
        if is_valid_http_url(url):
            if url.lower().startswith("https://"):
                return url
            http_urls.append(url)
    return http_urls[0] if http_urls else None


def extract_currency_from_flight(flight, default_currency=""):
    buy_link = flight.get("buy_link")
    if isinstance(buy_link, str) and "curr=" in buy_link:
        try:
            vals = parse_qs(urlparse(buy_link).query).get("curr")
            if vals and len(vals[0]) == 3 and vals[0].isalpha():
                return vals[0].upper()
        except ValueError:
            pass
    explicit = flight.get("currency")
    if isinstance(explicit, str) and len(explicit.strip()) == 3 and explicit.strip().isalpha():
        return explicit.strip().upper()
    return default_currency.upper() if default_currency else ""


def _flight_metric(flight, *keys):
    for key in keys:
        val = _num(flight.get(key))
        if val is not None:
            return val
    return None


def _dedup_flights(flights):
    seen, unique = set(), []
    for f in flights:
        token = f.get("booking_token") or f.get("departure_token")
        if isinstance(token, str) and token.strip():
            key = ("tok", token.strip())
        else:
            key = (
                f.get("airline") or f.get("departure_flight_airline"),
                f.get("flight_number"),
                f.get("from_airport"),
                f.get("to_airport"),
                _flight_metric(f, "price_as_number", "total_price_as_number"),
                _flight_metric(f, "duration_seconds", "total_duration_seconds"),
                _flight_metric(f, "stops", "total_stops"),
                f.get("departure_description") or f.get("departure_flight_departure_description"),
                f.get("arrival_description") or f.get("departure_flight_arrival_description"),
            )
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


def rank_flight_results(result, limit=5, *, direct_only=False, max_price=None):
    if isinstance(result, dict) and result.get("error"):
        return result
    if not isinstance(result, list):
        return {"error": "Unexpected flight API response", "result": result}

    flights = _dedup_flights([
        f for f in result
        if isinstance(f, dict) and _flight_metric(f, "price_as_number", "total_price_as_number") is not None
    ])
    if direct_only:
        flights = [f for f in flights if _flight_metric(f, "stops", "total_stops") == 0]
    if max_price is not None and max_price > 0:
        flights = [f for f in flights if (_flight_metric(f, "price_as_number", "total_price_as_number") or float("inf")) <= max_price]
    if not flights:
        return {"error": "No flights matched your filters or returned numeric prices.", "total_results": 0}

    def _p(f): return _flight_metric(f, "price_as_number", "total_price_as_number")
    def _d(f): return _flight_metric(f, "duration_seconds", "total_duration_seconds")
    def _s(f): return _flight_metric(f, "stops", "total_stops")

    with_dur = [f for f in flights if _d(f) is not None]
    direct = [f for f in flights if _s(f) == 0]
    ranked = sorted(flights, key=lambda f: (_p(f) or float("inf"), _d(f) or float("inf"), _s(f) or float("inf")))
    providers = list(dict.fromkeys(str(f.get("provider") or "rapidapi") for f in flights))
    return {
        "total_results": len(flights),
        "provider": providers[0] if len(providers) == 1 else ", ".join(providers),
        "ranking_rule": "Price first, then duration, then stops",
        "cheapest_flight": min(flights, key=_p),
        "shortest_flight": min(with_dur, key=_d) if with_dur else None,
        "direct_flights_available": bool(direct),
        "direct_flights_count": len(direct),
        "top_options": ranked if limit is None else ranked[:limit],
    }


def normalize_cheapest_dates_results(raw_result, default_currency="USD"):
    if isinstance(raw_result, dict) and raw_result.get("error"):
        return raw_result
    if not isinstance(raw_result, dict):
        return {"error": "Unexpected cheapest-dates API response.", "result": raw_result}

    currency = str(raw_result.get("currency") or default_currency)
    raw_dates = raw_result.get("dates") if isinstance(raw_result.get("dates"), list) else []
    dates, urls = [], {}
    for item in raw_dates:
        if not isinstance(item, dict) or _num(item.get("price")) is None:
            continue
        dep, ret = item.get("departure_date"), item.get("return_date")
        link = extract_booking_url(item)
        if link and dep:
            urls[(dep, ret)] = link
        dates.append({"departure_date": dep, "return_date": ret, "price": item["price"], "currency": currency, "buy_link": link})
    dates.sort(key=lambda x: x["price"])

    raw_cheapest = raw_result.get("cheapest")
    cheapest = None
    if isinstance(raw_cheapest, dict) and raw_cheapest.get("price") is not None:
        dep, ret = raw_cheapest.get("departure_date"), raw_cheapest.get("return_date")
        cheapest = {
            "departure_date": dep,
            "return_date": ret,
            "price": raw_cheapest.get("price"),
            "currency": currency,
            "buy_link": extract_booking_url(raw_cheapest) or urls.get((dep, ret)),
        }
    elif dates:
        cheapest = dates[0]

    return {
        "currency": currency,
        "provider": raw_result.get("provider", "rapidapi"),
        "trip_type": raw_result.get("trip_type"),
        "nights": raw_result.get("nights"),
        "dates_searched": raw_result.get("dates_searched", len(raw_dates)),
        "dates_with_price": len(dates),
        "cheapest": cheapest,
        "dates": dates,
    }