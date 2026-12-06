"""Nuitée (LiteAPI) Hotel Rates API integration tools with fallback placeholder.

Uses `POST https://api.liteapi.travel/v3.0/hotels/rates` with `X-API-Key`
authentication read dynamically from `NUITEE_API_KEY`.
"""
from __future__ import annotations
import logging
import os
import time
from datetime import date
from typing import Any
import requests
from dotenv import load_dotenv
from tools.flight_tools import (
    extract_booking_url,
    is_valid_http_url,
    normalize_currency,
    validate_date_range,
)

load_dotenv()

logger = logging.getLogger(__name__)

# --------------------------------------------------
# NUITEE (LITEAPI) CONFIGURATION
# --------------------------------------------------
NUITEE_BASE_URL: str = "https://api.liteapi.travel/v3.0"
NUITEE_RATES_ENDPOINT: str = "/hotels/rates"
NUITEE_RATES_URL: str = f"{NUITEE_BASE_URL}{NUITEE_RATES_ENDPOINT}"
DEFAULT_TIMEOUT_SECONDS: int = 25

def _get_nuitee_headers() -> dict[str, str]:
    """Build Nuitée request headers dynamically from `NUITEE_API_KEY`."""
    api_key = (os.getenv("NUITEE_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("NUITEE_API_KEY is missing. Add it to your .env file.")

    return {
        "X-API-Key": api_key,
        "Content-Type": "application/json",
        "accept": "application/json",
    }

def _validate_nationality(value: Any) -> str:
    """Validate a 2-letter ISO guest nationality code (e.g. 'US', 'EG')."""
    if isinstance(value, str):
        cleaned = value.strip().upper()
        if len(cleaned) == 2 and cleaned.isalpha():
            return cleaned
    raise ValueError(
        f"Invalid guest_nationality: '{value}'. "
        "Provide a 2-letter ISO country code such as US, EG, or GB."
    )

def build_hotel_rates_payload(
    *,
    checkin: str,
    checkout: str,
    adults: int = 2,
    children_ages: list[int] | None = None,
    rooms: int = 1,
    currency: str = "USD",
    guest_nationality: str = "US",
    city_name: str | None = None,
    country_code: str | None = None,
    iata_code: str | None = None,
    hotel_ids: list[str] | None = None,
    ai_search: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    radius: int | None = None,
    place_id: str | None = None,
    limit: int = 10,
    offset: int | None = None,
    max_rates_per_hotel: int = 3,
    room_mapping: bool = True,
    refundable_only: bool = False,
    star_rating: list[int] | None = None,
    min_rating: float | None = None,
    board_types: list[str] | None = None,
    facilities: list[int] | None = None,
    hotel_name: str | None = None,
    session_id: str | None = None,
    timeout: int = 10,
) -> dict[str, Any]:
    """Validate inputs and construct a Nuitée `/v3.0/hotels/rates` request body."""
    clean_checkin, clean_checkout = validate_date_range(
        checkin,
        checkout,
        start_field="checkin",
        end_field="checkout",
        allow_equal=False,
    )

    if not isinstance(adults, int) or isinstance(adults, bool) or adults < 1:
        raise ValueError("adults must be at least 1.")
    if not isinstance(rooms, int) or isinstance(rooms, bool) or rooms < 1:
        raise ValueError("rooms must be at least 1.")

    clean_children: list[int] = []
    if children_ages:
        for age in children_ages:
            if not isinstance(age, int) or isinstance(age, bool) or age < 0 or age > 17:
                raise ValueError("Each child age must be an integer between 0 and 17.")
            clean_children.append(age)

    clean_currency = normalize_currency(currency)
    clean_nationality = _validate_nationality(guest_nationality)

    occupancy: dict[str, Any] = {
        "rooms": rooms,
        "adults": adults,
    }
    if clean_children:
        occupancy["children"] = clean_children

    payload: dict[str, Any] = {
        "occupancies": [occupancy],
        "currency": clean_currency,
        "guestNationality": clean_nationality,
        "checkin": clean_checkin,
        "checkout": clean_checkout,
        "roomMapping": bool(room_mapping),
        "limit": max(1, int(limit)),
        "maxRatesPerHotel": max(1, int(max_rates_per_hotel)),
        "timeout": max(1, int(timeout)),
    }

    # Documented restriction: iataCode cannot be combined with aiSearch.
    if iata_code and ai_search:
        raise ValueError("Cannot combine iata_code with ai_search.")

    has_location = False
    if city_name and city_name.strip():
        if not country_code or len(country_code.strip()) != 2 or not country_code.strip().isalpha():
            raise ValueError(
                "country_code (2-letter ISO, e.g. 'GB') is required when searching by city_name."
            )
        payload["cityName"] = city_name.strip()
        payload["countryCode"] = country_code.strip().upper()
        has_location = True
    elif country_code and not (ai_search or iata_code or hotel_ids or place_id):
        raise ValueError("city_name is required when providing country_code alone.")

    if iata_code and iata_code.strip():
        clean_iata = iata_code.strip().upper()
        if len(clean_iata) != 3 or not clean_iata.isalpha():
            raise ValueError(f"Invalid iata_code: '{iata_code}'.")
        payload["iataCode"] = clean_iata
        has_location = True

    if hotel_ids:
        cleaned_ids = [hid.strip() for hid in hotel_ids if isinstance(hid, str) and hid.strip()]
        if not cleaned_ids:
            raise ValueError("hotel_ids must contain at least one valid hotel ID.")
        payload["hotelIds"] = cleaned_ids
        has_location = True

    if ai_search and ai_search.strip():
        payload["aiSearch"] = ai_search.strip()
        if country_code and len(country_code.strip()) == 2 and "countryCode" not in payload:
            payload["countryCode"] = country_code.strip().upper()
        has_location = True

    if latitude is not None and longitude is not None:
        payload["latitude"] = float(latitude)
        payload["longitude"] = float(longitude)
        if radius is not None:
            payload["radius"] = int(radius)
        has_location = True

    if place_id and place_id.strip():
        payload["placeId"] = place_id.strip()
        has_location = True

    if not has_location:
        raise ValueError(
            "Provide a hotel destination (city_name + country_code, iata_code, hotel_ids, or ai_search)."
        )

    # Optional supported filters — only added when specified
    if offset is not None:
        payload["offset"] = max(0, int(offset))
    if refundable_only:
        payload["refundableRatesOnly"] = True
    if star_rating:
        payload["starRating"] = [int(s) for s in star_rating]
    if min_rating is not None and min_rating > 0:
        payload["minRating"] = float(min_rating)
    if board_types:
        payload["boardTypes"] = [str(b).strip().upper() for b in board_types if str(b).strip()]
    if facilities:
        payload["facilities"] = [int(f) for f in facilities]
    if hotel_name and hotel_name.strip():
        payload["hotelName"] = hotel_name.strip()
    if session_id and session_id.strip():
        payload["sessionId"] = session_id.strip()

    return payload

def _as_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _classify_nuitee_http_error(status_code: int | None) -> tuple[str, str]:
    """Map Nuitée HTTP status codes to clear error codes and user-safe messages."""
    status_map = {
        401: ("AUTH_ERROR", "Nuitée API authentication failed. Please verify your NUITEE_API_KEY."),
        403: ("AUTH_ERROR", "Nuitée API authentication failed. Please verify your NUITEE_API_KEY."),
        400: ("BAD_REQUEST", "Hotel search request was rejected due to invalid search parameters."),
        429: ("RATE_LIMITED", "Nuitée hotel API rate limit reached. Please wait and try again."),
    }
    if status_code in status_map:
        return status_map[status_code]
    if status_code is not None and 500 <= status_code < 600:
        return ("UPSTREAM_ERROR", "Nuitée hotel provider is temporarily unavailable. Please try again shortly.")
    return ("UPSTREAM_ERROR", "Nuitée hotel provider returned an unexpected error.")

def _should_try_hotel_fallback(result: Any) -> bool:
    """Only trigger fallback on temporary outages or empty results, never auth/bad input."""
    if not isinstance(result, dict):
        return False
    if result.get("error"):
        code = result.get("error_code")
        status = result.get("status_code")
        if code in ("AUTH_ERROR", "BAD_REQUEST") or status in (400, 401, 403):
            return False
        return code in (
            "UPSTREAM_ERROR",
            "TIMEOUT",
            "CONNECTION_ERROR",
            "RATE_LIMITED",
            "INVALID_RESPONSE",
        )
    data = result.get("data")
    return isinstance(data, list) and len(data) == 0

def fallback_hotel_search(payload: dict[str, Any]) -> dict[str, Any]:
    """Empty fallback placeholder for a secondary hotel API provider.

    Reads `HOTEL_FALLBACK_URL` dynamically. When unconfigured, returns a clear
    message instead of pretending the fallback succeeded.
    """
    fallback_url = (os.getenv("HOTEL_FALLBACK_URL") or "").strip()
    if not fallback_url:
        return {
            "error": "Hotel fallback provider is not configured yet.",
            "error_code": "FALLBACK_NOT_CONFIGURED",
            "fallback_configured": False,
        }

    headers = {"Content-Type": "application/json"}
    fallback_key = (os.getenv("HOTEL_FALLBACK_KEY") or "").strip()
    if fallback_key:
        headers["X-API-Key"] = fallback_key

    try:
        response = requests.post(
            fallback_url.rstrip("/") + NUITEE_RATES_ENDPOINT,
            headers=headers,
            json=payload,
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException:
        return {
            "error": "Hotel fallback provider request failed.",
            "error_code": "FALLBACK_ERROR",
            "fallback_configured": True,
        }
    except ValueError:
        return {
            "error": "Hotel fallback provider returned an invalid JSON response.",
            "error_code": "FALLBACK_ERROR",
            "fallback_configured": True,
        }

def search_hotel_rates(**kwargs: Any) -> dict[str, Any]:
    """Search hotel availability and rates using the Nuitée LiteAPI v3.0 endpoint."""
    correlation_id = kwargs.pop("correlation_id", None)
    payload = build_hotel_rates_payload(**kwargs)
    headers = _get_nuitee_headers()
    cid = correlation_id or "-"
    started = time.perf_counter()

    primary_result: dict[str, Any]
    try:
        response = requests.post(
            NUITEE_RATES_URL,
            headers=headers,
            json=payload,
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "Nuitée hotel API succeeded correlation_id=%s status=%s duration_ms=%.1f",
            cid,
            getattr(response, "status_code", 200),
            elapsed_ms,
        )
        primary_result = response.json()

    except requests.exceptions.Timeout:
        logger.warning("Nuitée hotel API timed out correlation_id=%s", cid)
        primary_result = {
            "error": "Nuitée hotel API request timed out. Please try again.",
            "error_code": "TIMEOUT",
        }

    except requests.exceptions.HTTPError as error:
        resp = error.response
        status_code = resp.status_code if resp is not None else None
        logger.warning(
            "Nuitée hotel API HTTP error correlation_id=%s status=%s",
            cid,
            status_code,
        )
        error_code, safe_msg = _classify_nuitee_http_error(status_code)
        primary_result = {
            "error": safe_msg,
            "error_code": error_code,
            "status_code": status_code,
        }

    except requests.exceptions.RequestException as error:
        logger.warning(
            "Nuitée hotel API connection error correlation_id=%s error_type=%s",
            cid,
            type(error).__name__,
        )
        primary_result = {
            "error": "Nuitée hotel API connection failed. Check your network and try again.",
            "error_code": "CONNECTION_ERROR",
        }

    except ValueError:
        logger.warning("Nuitée hotel API returned invalid JSON correlation_id=%s", cid)
        primary_result = {
            "error": "Nuitée hotel API returned an invalid response.",
            "error_code": "INVALID_RESPONSE",
        }

    if _should_try_hotel_fallback(primary_result):
        fallback_url = (os.getenv("HOTEL_FALLBACK_URL") or "").strip()
        if fallback_url:
            fallback_result = fallback_hotel_search(payload)
            if not fallback_result.get("error"):
                return fallback_result
        elif primary_result.get("error"):
            primary_result = {
                **primary_result,
                "fallback_note": "Hotel fallback provider is not configured yet.",
            }
        else:
            primary_result = {
                **primary_result,
                "fallback_note": "No hotel rates returned and fallback provider is not configured yet.",
            }

    return primary_result

# --------------------------------------------------
# HOTEL RESPONSE PARSING, TAXES, SORTING & LINKS
# --------------------------------------------------
def _extract_hotel_rate_breakdown(
    room_type: dict[str, Any],
    rate: dict[str, Any],
    default_currency: str,
) -> dict[str, Any] | None:
    """Extract quoted total, currency, included/excluded taxes, and base price."""
    quoted_total: float | None = None
    currency = ""
    taxes_breakdown: list[dict[str, Any]] = []
    included_taxes: float | None = None
    excluded_taxes: float = 0.0

    retail_rate = rate.get("retailRate")
    if isinstance(retail_rate, dict):
        totals = retail_rate.get("total")
        if isinstance(totals, list) and totals and isinstance(totals[0], dict):
            amount = _as_float(totals[0].get("amount"))
            if amount is not None:
                quoted_total = amount
                currency = str(totals[0].get("currency") or "")

        taxes = retail_rate.get("taxesAndFees")
        if isinstance(taxes, list) and taxes:
            inc_sum = 0.0
            exc_sum = 0.0
            has_inc = False
            for tax in taxes:
                if not isinstance(tax, dict):
                    continue
                t_val = _as_float(tax.get("amount"))
                if t_val is None:
                    continue
                t_curr = str(tax.get("currency") or currency or default_currency).upper()
                included = bool(tax.get("included"))
                desc = str(tax.get("description") or "tax_or_fee").replace("_", " ")
                taxes_breakdown.append(
                    {
                        "description": desc,
                        "amount": round(t_val, 2),
                        "currency": t_curr,
                        "included": included,
                    }
                )
                target_curr = (currency or default_currency).upper()
                if not t_curr or t_curr == target_curr:
                    if included:
                        inc_sum += t_val
                        has_inc = True
                    else:
                        exc_sum += t_val
            if has_inc:
                included_taxes = round(inc_sum, 2)
            excluded_taxes = round(exc_sum, 2)

    if quoted_total is None:
        offer_retail = room_type.get("offerRetailRate")
        if isinstance(offer_retail, dict):
            amount = _as_float(offer_retail.get("amount"))
            if amount is not None:
                quoted_total = amount
                currency = str(offer_retail.get("currency") or "")

    if quoted_total is None:
        return None

    clean_curr = (currency or default_currency).upper()
    total_price = round(quoted_total + excluded_taxes, 2)
    base_price: float | None = None
    if included_taxes is not None and 0 < included_taxes <= quoted_total:
        base_price = round(quoted_total - included_taxes, 2)

    return {
        "quoted_total": round(quoted_total, 2),
        "total_price": total_price,
        "base_price": base_price,
        "included_taxes_amount": included_taxes,
        "excluded_taxes_amount": excluded_taxes if excluded_taxes > 0 else 0.0,
        "taxes_included": (
            all(item["included"] for item in taxes_breakdown)
            if taxes_breakdown
            else None
        ),
        "taxes_breakdown": taxes_breakdown,
        "currency": clean_curr,
    }

def _calculate_nights(checkin: str | None, checkout: str | None) -> int | None:
    if not checkin or not checkout:
        return None
    try:
        ci = date.fromisoformat(checkin.strip())
        co = date.fromisoformat(checkout.strip())
        diff = (co - ci).days
        return diff if diff > 0 else None
    except ValueError:
        return None

def parse_hotel_rates_response(
    raw_response: Any,
    *,
    default_currency: str = "USD",
    checkin: str | None = None,
    checkout: str | None = None,
    max_budget: float | None = None,
    refundable_only: bool = False,
    min_rating: float | None = None,
    meal_plan: str | None = None,
    sort_by: str = "cheapest",
) -> dict[str, Any]:
    """Parse, compare offers, filter, and sort Nuitée `/v3.0/hotels/rates` results.

    Extracts only verified fields from Nuitée without inventing prices or URLs.
    `total_price` / `best_price` represent the total stay price including
    taxes and fees returned by Nuitée for the requested dates and occupancy.
    """
    if isinstance(raw_response, dict) and raw_response.get("error"):
        return raw_response

    if not isinstance(raw_response, dict):
        return {"error": "Unexpected hotel API response format."}

    hotels_meta_by_id: dict[str, dict[str, Any]] = {}
    for item in raw_response.get("hotels") or []:
        if isinstance(item, dict) and item.get("id"):
            hotels_meta_by_id[str(item["id"])] = item

    raw_data = raw_response.get("data")
    if not isinstance(raw_data, list):
        raw_data = []

    nights = _calculate_nights(checkin, checkout)
    meal_filter = meal_plan.strip().lower() if isinstance(meal_plan, str) and meal_plan.strip() else None
    parsed_hotels: list[dict[str, Any]] = []

    for hotel_entry in raw_data:
        if not isinstance(hotel_entry, dict):
            continue

        hotel_id = str(hotel_entry.get("hotelId") or "")
        if not hotel_id:
            continue

        meta = hotels_meta_by_id.get(hotel_id, {})
        rating = meta.get("rating")
        if min_rating is not None and min_rating > 0:
            if not isinstance(rating, (int, float)) or rating < min_rating:
                continue

        candidate_offers: list[dict[str, Any]] = []
        hotel_booking_url = extract_booking_url(meta)

        for room_type in hotel_entry.get("roomTypes") or []:
            if not isinstance(room_type, dict):
                continue

            offer_id = room_type.get("offerId") or ""
            supplier = str(room_type.get("supplier") or "nuitee")
            for rate in room_type.get("rates") or []:
                if not isinstance(rate, dict):
                    continue

                pricing = _extract_hotel_rate_breakdown(room_type, rate, default_currency)
                if pricing is None:
                    continue

                total_stay_price = pricing["total_price"]
                if max_budget is not None and max_budget > 0 and total_stay_price > max_budget:
                    continue

                cancel_info = rate.get("cancellationPolicies") or {}
                refundable_tag = str(cancel_info.get("refundableTag") or "").upper()
                is_refundable = refundable_tag == "RFN"
                if refundable_only and not is_refundable:
                    continue

                board_type = str(rate.get("boardType") or "")
                board_name = str(rate.get("boardName") or "")
                if meal_filter and meal_filter not in f"{board_type} {board_name}".lower():
                    continue

                cancel_policies = cancel_info.get("cancelPolicyInfos") or []
                free_cancel_until = None
                if isinstance(cancel_policies, list) and cancel_policies and isinstance(cancel_policies[0], dict):
                    free_cancel_until = cancel_policies[0].get("cancelTime")

                offer_url = extract_booking_url(rate) or extract_booking_url(room_type) or hotel_booking_url
                candidate_offers.append(
                    {
                        "room_name": str(rate.get("name") or "Standard Room"),
                        "price": total_stay_price,
                        "total_price": total_stay_price,
                        "quoted_total": pricing["quoted_total"],
                        "base_price": pricing["base_price"],
                        "included_taxes_amount": pricing["included_taxes_amount"],
                        "excluded_taxes_amount": pricing["excluded_taxes_amount"],
                        "taxes_included": pricing["taxes_included"],
                        "taxes_breakdown": pricing["taxes_breakdown"],
                        "currency": pricing["currency"],
                        "board_type": board_type,
                        "board_name": board_name or "Room Only",
                        "refundable": is_refundable,
                        "refundable_tag": refundable_tag or "UNKNOWN",
                        "free_cancellation_until": free_cancel_until,
                        "rate_id": str(rate.get("rateId") or ""),
                        "offer_id": str(offer_id),
                        "supplier": supplier,
                        "booking_url": offer_url,
                    }
                )

        if not candidate_offers:
            continue

        candidate_offers.sort(key=lambda offer: offer["total_price"])
        best_offer = candidate_offers[0]

        photo_url = meta.get("main_photo") or meta.get("thumbnail")
        safe_photo = photo_url if is_valid_http_url(photo_url) else None

        best_summary = {k: v for k, v in best_offer.items() if k != "price"}
        parsed_hotels.append(
            {
                **best_summary,
                "hotel_id": hotel_id,
                "name": str(meta.get("name") or f"Hotel {hotel_id}"),
                "address": str(meta.get("address") or ""),
                "city_name": str(meta.get("city_name") or ""),
                "country_code": str(meta.get("country_code") or ""),
                "rating": rating if isinstance(rating, (int, float)) else None,
                "stars": meta.get("stars") if isinstance(meta.get("stars"), (int, float)) else None,
                "review_count": (
                    meta.get("review_count")
                    if isinstance(meta.get("review_count"), int)
                    else None
                ),
                "photo_url": safe_photo,
                "best_price": best_offer["total_price"],
                "nights": nights,
                "offers_compared_count": len(candidate_offers),
                "offers": candidate_offers,
            }
        )

    scope_note = (
        "Compared returned offers from Nuitée LiteAPI for the selected dates and occupancy only; "
        "external booking sites and OTAs were not queried."
    )

    if not parsed_hotels:
        return {
            "total_results": 0,
            "sandbox": bool(raw_response.get("sandbox")),
            "hotels": [],
            "cheapest_hotel": None,
            "highest_rated_hotel": None,
            "price_comparison_scope": scope_note,
            "fallback_note": raw_response.get("fallback_note"),
        }

    if sort_by == "rating":
        parsed_hotels.sort(
            key=lambda h: (
                -(h["rating"] if isinstance(h["rating"], (int, float)) else -1.0),
                h["best_price"],
            )
        )
    else:
        parsed_hotels.sort(key=lambda h: h["best_price"])

    cheapest_hotel = min(parsed_hotels, key=lambda h: h["best_price"])
    rated_hotels = [h for h in parsed_hotels if isinstance(h["rating"], (int, float))]
    highest_rated = max(rated_hotels, key=lambda h: h["rating"]) if rated_hotels else None

    return {
        "total_results": len(parsed_hotels),
        "sandbox": bool(raw_response.get("sandbox")),
        "nights": nights,
        "cheapest_hotel": cheapest_hotel,
        "highest_rated_hotel": highest_rated,
        "hotels": parsed_hotels,
        "price_comparison_scope": scope_note,
        "fallback_note": raw_response.get("fallback_note"),
    }