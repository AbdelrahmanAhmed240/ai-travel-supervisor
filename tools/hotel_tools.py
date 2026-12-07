import os
import logging
import requests
from datetime import date
from urllib.parse import urlencode, urlparse
from typing import Any
from config import get_serpapi_key
from tools.flight_tools import (
    extract_booking_url,
    is_valid_http_url,
    normalize_currency,
    validate_date_range,
)

logger = logging.getLogger(__name__)

NUITEE_URL = "https://api.liteapi.travel/v3.0/hotels/rates"
SERPAPI_URL = "https://serpapi.com/search.json"
TIMEOUT = 25

def _float(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

def _headers():
    key = os.getenv("NUITEE_API_KEY", "").strip()
    if not key:
        raise ValueError("NUITEE_API_KEY is missing.")
    return {"X-API-Key": key, "Content-Type": "application/json"}

def build_hotel_rates_payload(
    *,
    checkin,
    checkout,
    adults=2,
    children_ages=None,
    rooms=1,
    currency="USD",
    guest_nationality="US",
    city_name=None,
    country_code=None,
    iata_code=None,
    hotel_ids=None,
    ai_search=None,
    latitude=None,
    longitude=None,
    radius=None,
    place_id=None,
    limit=10,
    offset=None,
    max_rates_per_hotel=3,
    room_mapping=True,
    refundable_only=False,
    star_rating=None,
    min_rating=None,
    board_types=None,
    facilities=None,
    hotel_name=None,
    session_id=None,
    timeout=10,
):
    checkin, checkout = validate_date_range(
        checkin, checkout,
        start_field="checkin",
        end_field="checkout",
        allow_equal=False,
    )

    if not isinstance(adults, int) or isinstance(adults, bool) or adults < 1:
        raise ValueError("adults must be at least 1.")
    if not isinstance(rooms, int) or isinstance(rooms, bool) or rooms < 1:
        raise ValueError("rooms must be at least 1.")

    children = children_ages or []
    if any(not isinstance(age, int) or isinstance(age, bool) or not 0 <= age <= 17 for age in children):
        raise ValueError("Child ages must be between 0 and 17.")

    nationality = guest_nationality.strip().upper()
    if len(nationality) != 2 or not nationality.isalpha():
        raise ValueError("guest_nationality must be a 2-letter country code.")

    if iata_code and ai_search:
        raise ValueError("Cannot combine iata_code with ai_search.")

    payload = {
        "occupancies": [{
            "rooms": rooms,
            "adults": adults,
            **({"children": children} if children else {}),
        }],
        "currency": normalize_currency(currency),
        "guestNationality": nationality,
        "checkin": checkin,
        "checkout": checkout,
        "roomMapping": bool(room_mapping),
        "limit": max(1, int(limit)),
        "maxRatesPerHotel": max(1, int(max_rates_per_hotel)),
        "timeout": max(1, int(timeout)),
    }

    if city_name:
        if not country_code or len(country_code.strip()) != 2:
            raise ValueError("A 2-letter country_code is required with city_name.")
        payload.update(cityName=city_name.strip(), countryCode=country_code.strip().upper())
    elif country_code and not any([ai_search, iata_code, hotel_ids, place_id]):
        raise ValueError("city_name is required with country_code.")

    if iata_code:
        code = iata_code.strip().upper()
        if len(code) != 3 or not code.isalpha():
            raise ValueError("Invalid IATA code.")
        payload["iataCode"] = code

    if hotel_ids:
        ids = [item.strip() for item in hotel_ids if isinstance(item, str) and item.strip()]
        if not ids:
            raise ValueError("No valid hotel IDs provided.")
        payload["hotelIds"] = ids

    if ai_search:
        payload["aiSearch"] = ai_search.strip()
        if country_code and "countryCode" not in payload:
            payload["countryCode"] = country_code.strip().upper()

    if latitude is not None and longitude is not None:
        payload.update(latitude=float(latitude), longitude=float(longitude))
        if radius is not None:
            payload["radius"] = int(radius)

    if place_id:
        payload["placeId"] = place_id.strip()

    if not any(key in payload for key in ("cityName", "iataCode", "hotelIds", "aiSearch", "latitude", "placeId")):
        raise ValueError("Provide a hotel destination.")

    if offset is not None:
        payload["offset"] = max(0, int(offset))
    if refundable_only:
        payload["refundableRatesOnly"] = True
    if star_rating:
        payload["starRating"] = [int(x) for x in star_rating]
    if min_rating is not None and min_rating > 0:
        payload["minRating"] = float(min_rating)
    if board_types:
        payload["boardTypes"] = [str(x).strip().upper() for x in board_types if str(x).strip()]
    if facilities:
        payload["facilities"] = [int(x) for x in facilities]
    if hotel_name:
        payload["hotelName"] = hotel_name.strip()
    if session_id:
        payload["sessionId"] = session_id.strip()

    return payload

def _normalize_serpapi_hotels(raw, payload):
    currency = payload.get("currency", "USD")
    hotels, data = [], []

    for i, prop in enumerate(raw.get("properties", [])[:payload.get("limit", 10)], 1):
        if not isinstance(prop, dict):
            continue

        rates = prop.get("total_rate") or {}
        before = _float(rates.get("extracted_before_taxes_fees"))
        after = _float(rates.get("extracted_after_taxes_fees"))
        total = after if after is not None else (_float(rates.get("extracted_lowest")) or _float(rates.get("extracted_display_price")))

        if total is None:
            continue

        amenities = " ".join(prop.get("amenities") or []).lower()
        if "free breakfast" in amenities or "breakfast included" in amenities:
            board = ("BB", "Breakfast Included")
        elif "breakfast" in amenities:
            board = ("BB", "Breakfast Available")
        else:
            board = ("RO", "See provider listing")
        refundable = "RFN" if "free cancellation" in amenities else "UNKNOWN"

        taxes = []
        if before is not None and after is not None and after > before:
            taxes.append({
                "description": "taxes_and_fees",
                "amount": round(after - before, 2),
                "currency": currency,
                "included": True,
            })

        photo = None
        for img in prop.get("images", []):
            if isinstance(img, dict):
                candidate = img.get("thumbnail") or img.get("original_image")
                if is_valid_http_url(candidate):
                    photo = candidate
                    break

        hotel_id = str(prop.get("property_token") or f"serpapi-{i}")
        link = prop.get("link")
        if not _safe_link(link):
            link = None

        hotels.append({
            "id": hotel_id,
            "name": prop.get("name", f"Hotel {i}"),
            "address": "",
            "city_name": payload.get("cityName", ""),
            "country_code": payload.get("countryCode", ""),
            "rating": _float(prop.get("overall_rating")),
            "stars": _float(prop.get("extracted_hotel_class")),
            "review_count": prop.get("reviews") if isinstance(prop.get("reviews"), int) else None,
            "main_photo": photo,
            "booking_url": link,
        })

        data.append({
            "hotelId": hotel_id,
            "roomTypes": [{
                "roomTypeId": "google-hotels",
                "offerId": hotel_id,
                "supplier": "google_hotels_serpapi",
                "offerRetailRate": {"amount": total, "currency": currency},
                "rates": [{
                    "rateId": hotel_id,
                    "name": prop.get("type", "Hotel room"),
                    "boardType": board[0],
                    "boardName": board[1],
                    "booking_url": link,
                    "retailRate": {
                        "total": [{"amount": total, "currency": currency}],
                        "taxesAndFees": taxes,
                    },
                    "cancellationPolicies": {
                        "refundableTag": refundable,
                        "cancelPolicyInfos": [],
                    },
                }],
            }],
        })

    return {
        "provider": "serpapi",
        "sandbox": False,
        "hotels": hotels,
        "data": data,
        "price_comparison_scope": "Google Hotels search results. LiteAPI prebook and booking are unavailable.",
    }

def _safe_link(url):
    if not is_valid_http_url(url):
        return False
    host = (urlparse(str(url).strip()).hostname or "").lower()
    return "serpapi.com" not in host

def extract_hotel_booking_url(*records):
    """Return the first safe HTTP(S) booking URL from the given API records."""
    for record in records:
        url = extract_booking_url(record)
        if _safe_link(url):
            return url
    return None

def build_hotel_search_fallback_url(hotel_name, city_name="", checkin=None, checkout=None):
    """Build a Google Hotels lookup URL for a specific property and stay dates."""
    name = str(hotel_name or "").strip()
    if not name:
        return None
    city = str(city_name or "").strip()
    query = f"{name} {city}".strip() if city and city.lower() not in name.lower() else name
    params = {"q": query}
    if checkin:
        params["checkin"] = str(checkin).strip()
    if checkout:
        params["checkout"] = str(checkout).strip()
    return f"https://www.google.com/travel/hotels?{urlencode(params)}"

def _search_serpapi_hotels(payload, api_key):
    occupancy = payload["occupancies"][0]

    query = (
        payload.get("aiSearch")
        or f"Hotels in {payload.get('cityName', payload.get('iataCode', payload.get('hotelName', '')))}"
    )

    params = {
        "engine": "google_hotels",
        "q": query,
        "check_in_date": payload["checkin"],
        "check_out_date": payload["checkout"],
        "adults": occupancy["adults"],
        "currency": payload["currency"],
        "gl": payload.get("countryCode", payload.get("guestNationality", "US")).lower(),
        "hl": "en",
        "api_key": api_key,
    }

    if occupancy.get("children"):
        params["children"] = len(occupancy["children"])
        params["children_ages"] = ",".join(map(str, occupancy["children"]))

    try:
        response = requests.get(SERPAPI_URL, params=params, timeout=TIMEOUT)
        response.raise_for_status()
        raw = response.json()
    except (requests.RequestException, ValueError):
        return {"error": "SerpApi hotel search failed.", "error_code": "FALLBACK_ERROR"}

    if not isinstance(raw, dict) or raw.get("error"):
        return {"error": "SerpApi returned an invalid response.", "error_code": "FALLBACK_ERROR"}

    return _normalize_serpapi_hotels(raw, payload)

def fallback_hotel_search(payload):
    fallback_url = os.getenv("HOTEL_FALLBACK_URL", "").strip()

    if fallback_url.lower().startswith(("http://", "https://")):
        headers = {"Content-Type": "application/json"}
        key = os.getenv("HOTEL_FALLBACK_KEY", "").strip()
        if key:
            headers["X-API-Key"] = key

        try:
            response = requests.post(
                fallback_url.rstrip("/") + "/hotels/rates",
                headers=headers,
                json=payload,
                timeout=TIMEOUT,
            )
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError):
            return {"error": "Custom hotel fallback failed.", "error_code": "FALLBACK_ERROR"}

    key = get_serpapi_key("HOTEL_FALLBACK_URL")
    if key:
        return _search_serpapi_hotels(payload, key)

    return {
        "error": "Hotel fallback is not configured.",
        "error_code": "FALLBACK_NOT_CONFIGURED",
    }

def search_hotel_rates(**kwargs):
    correlation_id = kwargs.pop("correlation_id", "-")
    payload = build_hotel_rates_payload(**kwargs)
    try:
        headers = _headers()
    except ValueError as error:
        return {"error": str(error), "error_code": "CONFIG_ERROR"}

    try:
        response = requests.post(
            NUITEE_URL,
            headers=headers,
            json=payload,
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        result = response.json()

        if not isinstance(result, dict):
            raise ValueError("Invalid Nuitée response.")

        if result.get("data"):
            logger.info("Hotel API succeeded provider=nuitee correlation_id=%s", correlation_id)
            return result

        primary_error = "Nuitée returned no hotel rates."

    except requests.Timeout:
        primary_error = "Nuitée request timed out."
    except requests.HTTPError as error:
        status = error.response.status_code if error.response is not None else None
        if status in (401, 403):
            return {"error": f"Nuitée request failed with HTTP {status}.", "error_code": "AUTH_ERROR", "status_code": status}
        if status == 400:
            return {"error": f"Nuitée request failed with HTTP {status}.", "error_code": "BAD_REQUEST", "status_code": status}
        primary_error = f"Nuitée request failed with HTTP {status}."
    except (requests.RequestException, ValueError) as error:
        primary_error = f"Nuitée request failed: {type(error).__name__}."

    logger.warning("Nuitée failed. Trying fallback. correlation_id=%s", correlation_id)
    fallback = fallback_hotel_search(payload)

    if not fallback.get("error") and fallback.get("data"):
        logger.info("Hotel search served by fallback provider=%s correlation_id=%s", fallback.get("provider", "serpapi"), correlation_id)
        return fallback

    if fallback.get("error_code") == "FALLBACK_NOT_CONFIGURED":
        return {"error": primary_error, "fallback_note": fallback["error"]}

    return {
        "error": f"{primary_error} Fallback failed: {fallback.get('error', 'No results.')}",
        "error_code": "ALL_PROVIDERS_FAILED",
    }

def _price_breakdown(room, rate, currency):
    retail = rate.get("retailRate") or {}
    totals = retail.get("total") or []

    total = _float(totals[0].get("amount")) if totals and isinstance(totals[0], dict) else None
    curr = totals[0].get("currency", currency) if total is not None else currency

    if total is None:
        offer = room.get("offerRetailRate") or {}
        total = _float(offer.get("amount"))
        curr = offer.get("currency", currency)

    if total is None:
        return None

    taxes = retail.get("taxesAndFees") or []
    included = excluded = 0
    breakdown = []

    for tax in taxes:
        amount = _float(tax.get("amount")) if isinstance(tax, dict) else None
        if amount is None:
            continue

        tax_currency = str(tax.get("currency") or curr).upper()
        is_included = bool(tax.get("included"))

        breakdown.append({
            "description": str(tax.get("description") or "tax_or_fee").replace("_", " "),
            "amount": round(amount, 2),
            "currency": tax_currency,
            "included": is_included,
        })

        if tax_currency == str(curr).upper():
            if is_included:
                included += amount
            else:
                excluded += amount

    return {
        "quoted_total": round(total, 2),
        "total_price": round(total + excluded, 2),
        "base_price": round(total - included, 2) if 0 < included <= total else None,
        "included_taxes_amount": round(included, 2) if included else None,
        "excluded_taxes_amount": round(excluded, 2),
        "taxes_included": all(t["included"] for t in breakdown) if breakdown else None,
        "taxes_breakdown": breakdown,
        "currency": str(curr).upper(),
    }

def parse_hotel_rates_response(
    raw_response,
    *,
    default_currency="USD",
    checkin=None,
    checkout=None,
    max_budget=None,
    refundable_only=False,
    min_rating=None,
    meal_plan=None,
    sort_by="cheapest",
):
    if isinstance(raw_response, dict) and raw_response.get("error"):
        return raw_response
    if not isinstance(raw_response, dict):
        return {"error": "Unexpected hotel API response."}

    hotels_meta = {
        str(h["id"]): h
        for h in raw_response.get("hotels", [])
        if isinstance(h, dict) and h.get("id")
    }

    try:
        nights = (date.fromisoformat(checkout) - date.fromisoformat(checkin)).days
        nights = nights if nights > 0 else None
    except (ValueError, TypeError):
        nights = None

    meal_plan = meal_plan.strip().lower() if meal_plan else None
    results = []

    for hotel in raw_response.get("data", []):
        if not isinstance(hotel, dict):
            continue

        hotel_id = str(hotel.get("hotelId") or "")
        meta = hotels_meta.get(hotel_id, {})
        rating = meta.get("rating")

        if min_rating and (not isinstance(rating, (int, float)) or rating < min_rating):
            continue

        offers = []

        for room in hotel.get("roomTypes", []):
            if not isinstance(room, dict):
                continue

            for rate in room.get("rates", []):
                if not isinstance(rate, dict):
                    continue

                price = _price_breakdown(room, rate, default_currency)
                if not price:
                    continue

                if max_budget and max_budget > 0 and price["total_price"] > max_budget:
                    continue

                cancellation = rate.get("cancellationPolicies") or {}
                refundable_tag = str(cancellation.get("refundableTag") or "").upper()
                refundable = refundable_tag == "RFN"

                if refundable_only and not refundable:
                    continue

                board_type = str(rate.get("boardType") or "")
                board_name = str(rate.get("boardName") or "Room Only")

                if meal_plan and meal_plan not in f"{board_type} {board_name}".lower():
                    continue

                policies = cancellation.get("cancelPolicyInfos") or []
                cancel_until = (
                    policies[0].get("cancelTime")
                    if policies and isinstance(policies[0], dict)
                    else None
                )

                offers.append({
                    **price,
                    "price": price["total_price"],
                    "room_name": rate.get("name", "Standard Room"),
                    "board_type": board_type,
                    "board_name": board_name,
                    "refundable": refundable,
                    "refundable_tag": refundable_tag or "UNKNOWN",
                    "free_cancellation_until": cancel_until,
                    "rate_id": str(rate.get("rateId") or ""),
                    "offer_id": str(room.get("offerId") or ""),
                    "supplier": room.get("supplier", "nuitee"),
                    "booking_url": extract_hotel_booking_url(rate, room, meta),
                })

        if not offers:
            continue

        offers.sort(key=lambda x: x["total_price"])
        best = offers[0]

        photo = meta.get("main_photo") or meta.get("thumbnail")
        search_url = (
            None
            if best["booking_url"]
            else build_hotel_search_fallback_url(
                meta.get("name"),
                meta.get("city_name", ""),
                checkin=checkin,
                checkout=checkout,
            )
        )
        results.append({
            **{k: v for k, v in best.items() if k != "price"},
            "hotel_id": hotel_id,
            "name": meta.get("name", f"Hotel {hotel_id}"),
            "address": meta.get("address", ""),
            "city_name": meta.get("city_name", ""),
            "country_code": meta.get("country_code", ""),
            "rating": rating,
            "stars": meta.get("stars"),
            "review_count": meta.get("review_count"),
            "photo_url": photo if is_valid_http_url(photo) else None,
            "best_price": best["total_price"],
            "nights": nights,
            "offers_compared_count": len(offers),
            "offers": offers,
            "search_url": search_url,
        })

    if sort_by == "rating":
        results.sort(
            key=lambda h: (
                -(h["rating"] if isinstance(h["rating"], (int, float)) else -1),
                h["best_price"],
            )
        )
    else:
        results.sort(key=lambda h: h["best_price"])

    rated = [h for h in results if isinstance(h["rating"], (int, float))]

    return {
        "total_results": len(results),
        "provider": raw_response.get("provider", "nuitee"),
        "sandbox": bool(raw_response.get("sandbox")),
        "nights": nights,
        "cheapest_hotel": min(results, key=lambda h: h["best_price"]) if results else None,
        "highest_rated_hotel": max(rated, key=lambda h: h["rating"]) if rated else None,
        "hotels": results,
        "price_comparison_scope": raw_response.get(
            "price_comparison_scope",
            "Compared returned offers from the selected hotel provider.",
        ),
        "fallback_note": raw_response.get("fallback_note"),
    }