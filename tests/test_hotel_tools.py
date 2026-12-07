from datetime import date, timedelta
from unittest.mock import Mock, patch

import pytest
import requests

from tools import hotel_tools as ht


def _future_range(start_days=10, nights=3):
    checkin = date.today() + timedelta(days=start_days)
    checkout = checkin + timedelta(days=nights)
    return checkin.isoformat(), checkout.isoformat()


def _mock_http_error(status_code):
    response = Mock(status_code=status_code)
    err = requests.exceptions.HTTPError(f"HTTP {status_code}")
    err.response = response
    response.raise_for_status.side_effect = err
    return response


def test_build_hotel_payload_valid():
    checkin, checkout = _future_range()
    payload = ht.build_hotel_rates_payload(
        checkin=checkin,
        checkout=checkout,
        city_name="Alexandria",
        country_code="eg",
        adults=2,
        rooms=1,
        currency="egp",
        guest_nationality="eg",
        refundable_only=True,
    )

    assert payload["cityName"] == "Alexandria"
    assert payload["countryCode"] == "EG"
    assert payload["currency"] == "EGP"
    assert payload["guestNationality"] == "EG"
    assert payload["refundableRatesOnly"] is True
    assert payload["occupancies"] == [{"rooms": 1, "adults": 2}]


def test_build_hotel_payload_city_without_country_raises():
    checkin, checkout = _future_range()

    with pytest.raises(ValueError, match="country_code"):
        ht.build_hotel_rates_payload(checkin=checkin, checkout=checkout, city_name="Paris")


def test_build_hotel_payload_missing_destination_raises():
    checkin, checkout = _future_range()

    with pytest.raises(ValueError, match="destination"):
        ht.build_hotel_rates_payload(checkin=checkin, checkout=checkout)


def test_search_hotel_rates_missing_api_key(monkeypatch):
    monkeypatch.setenv("NUITEE_API_KEY", "")
    checkin, checkout = _future_range()

    result = ht.search_hotel_rates(
        checkin=checkin,
        checkout=checkout,
        city_name="London",
        country_code="GB",
    )

    assert result["error_code"] == "CONFIG_ERROR"


def test_search_hotel_rates_primary_success_skips_fallback(monkeypatch):
    monkeypatch.setenv("NUITEE_API_KEY", "test-nuitee-key")
    monkeypatch.setenv("HOTEL_FALLBACK_URL", "test-serp-key")
    checkin, checkout = _future_range()

    ok_resp = Mock()
    ok_resp.raise_for_status.return_value = None
    ok_resp.json.return_value = {"data": [{"hotelId": "h1"}], "hotels": [{"id": "h1", "name": "Nile Hotel"}]}

    with patch.object(ht.requests, "post", return_value=ok_resp) as mock_post, patch.object(
        ht.requests, "get"
    ) as mock_get:
        result = ht.search_hotel_rates(
            checkin=checkin,
            checkout=checkout,
            city_name="Cairo",
            country_code="EG",
        )

    assert result["hotels"][0]["name"] == "Nile Hotel"
    mock_post.assert_called_once()
    mock_get.assert_not_called()


def test_search_hotel_rates_auth_error_skips_fallback(monkeypatch):
    monkeypatch.setenv("NUITEE_API_KEY", "bad-key")
    monkeypatch.setenv("HOTEL_FALLBACK_URL", "test-serp-key")
    checkin, checkout = _future_range()

    with patch.object(ht.requests, "post", return_value=_mock_http_error(401)), patch.object(
        ht.requests, "get"
    ) as mock_get:
        result = ht.search_hotel_rates(
            checkin=checkin,
            checkout=checkout,
            city_name="Cairo",
            country_code="EG",
        )

    assert result["error_code"] == "AUTH_ERROR"
    mock_get.assert_not_called()


def test_search_hotel_rates_503_triggers_serpapi_fallback(monkeypatch):
    monkeypatch.setenv("NUITEE_API_KEY", "test-nuitee-key")
    monkeypatch.setenv("HOTEL_FALLBACK_URL", "test-serp-key")
    checkin, checkout = _future_range()

    serp_resp = Mock()
    serp_resp.raise_for_status.return_value = None
    serp_resp.json.return_value = {
        "properties": [
            {
                "property_token": "tok-1",
                "name": "SerpApi Grand Hotel",
                "overall_rating": 4.6,
                "extracted_hotel_class": 5,
                "reviews": 210,
                "link": "https://serpapi.com/internal-redirect",
                "amenities": ["Free breakfast", "Free cancellation"],
                "total_rate": {
                    "extracted_before_taxes_fees": 200,
                    "extracted_after_taxes_fees": 240,
                },
            },
            {
                "property_token": "tok-2",
                "name": "Direct Link Inn",
                "overall_rating": 4.2,
                "link": "https://hotel.example.com/book",
                "total_rate": {"extracted_lowest": 150},
            },
        ]
    }

    with patch.object(ht.requests, "post", return_value=_mock_http_error(503)), patch.object(
        ht.requests, "get", return_value=serp_resp
    ) as mock_get:
        raw = ht.search_hotel_rates(
            checkin=checkin,
            checkout=checkout,
            city_name="Cairo",
            country_code="EG",
            currency="USD",
        )

    assert raw["provider"] == "serpapi"
    assert raw["hotels"][0]["booking_url"] is None
    assert raw["hotels"][1]["booking_url"] == "https://hotel.example.com/book"
    mock_get.assert_called_once()

    parsed = ht.parse_hotel_rates_response(raw, default_currency="USD", checkin=checkin, checkout=checkout)
    assert parsed["total_results"] == 2
    assert parsed["cheapest_hotel"]["name"] == "Direct Link Inn"
    assert parsed["highest_rated_hotel"]["name"] == "SerpApi Grand Hotel"
    assert parsed["nights"] == 3


def test_search_hotel_rates_both_providers_fail(monkeypatch):
    monkeypatch.setenv("NUITEE_API_KEY", "test-nuitee-key")
    monkeypatch.setenv("HOTEL_FALLBACK_URL", "test-serp-key")
    checkin, checkout = _future_range()

    with patch.object(
        ht.requests, "post", side_effect=requests.exceptions.Timeout("nuitee timeout")
    ), patch.object(
        ht.requests, "get", side_effect=requests.exceptions.ConnectionError("serp error")
    ):
        result = ht.search_hotel_rates(
            checkin=checkin,
            checkout=checkout,
            city_name="Rome",
            country_code="IT",
        )

    assert result["error_code"] == "ALL_PROVIDERS_FAILED"


def test_parse_hotel_rates_filters_and_sorts():
    checkin, checkout = _future_range(start_days=14, nights=2)
    raw = {
        "provider": "nuitee",
        "sandbox": True,
        "hotels": [
            {"id": "h1", "name": "Budget Stay", "rating": 7.5},
            {"id": "h2", "name": "Luxury Palace", "rating": 9.3},
            {"id": "h3", "name": "Non Refundable Deal", "rating": 8.0},
        ],
        "data": [
            {
                "hotelId": "h1",
                "roomTypes": [
                    {
                        "offerId": "o1",
                        "rates": [
                            {
                                "rateId": "r1",
                                "name": "Standard",
                                "boardType": "RO",
                                "boardName": "Room Only",
                                "retailRate": {"total": [{"amount": 120, "currency": "USD"}]},
                                "cancellationPolicies": {"refundableTag": "RFN"},
                            }
                        ],
                    }
                ],
            },
            {
                "hotelId": "h2",
                "roomTypes": [
                    {
                        "offerId": "o2",
                        "rates": [
                            {
                                "rateId": "r2",
                                "name": "Suite",
                                "boardType": "BB",
                                "boardName": "Breakfast Included",
                                "retailRate": {"total": [{"amount": 400, "currency": "USD"}]},
                                "cancellationPolicies": {"refundableTag": "RFN"},
                            }
                        ],
                    }
                ],
            },
            {
                "hotelId": "h3",
                "roomTypes": [
                    {
                        "offerId": "o3",
                        "rates": [
                            {
                                "rateId": "r3",
                                "name": "Saver",
                                "boardType": "RO",
                                "boardName": "Room Only",
                                "retailRate": {"total": [{"amount": 90, "currency": "USD"}]},
                                "cancellationPolicies": {"refundableTag": "NRFN"},
                            }
                        ],
                    }
                ],
            },
        ],
    }

    parsed_cheapest = ht.parse_hotel_rates_response(
        raw,
        checkin=checkin,
        checkout=checkout,
        refundable_only=True,
        sort_by="cheapest",
    )
    assert [h["name"] for h in parsed_cheapest["hotels"]] == ["Budget Stay", "Luxury Palace"]
    assert parsed_cheapest["nights"] == 2

    parsed_rated = ht.parse_hotel_rates_response(
        raw,
        checkin=checkin,
        checkout=checkout,
        max_budget=450,
        min_rating=8.5,
        sort_by="rating",
    )
    assert [h["name"] for h in parsed_rated["hotels"]] == ["Luxury Palace"]


def test_extract_hotel_booking_url_filters_unsafe_and_serpapi():
    assert ht.extract_hotel_booking_url({"booking_url": "https://hotel.example.com/book"}) == "https://hotel.example.com/book"
    assert ht.extract_hotel_booking_url({"booking_url": "javascript:alert(1)"}, {"url": "https://safe.example.com"}) == "https://safe.example.com"
    assert ht.extract_hotel_booking_url({"booking_url": "https://serpapi.com/redirect"}) is None
    assert ht.extract_hotel_booking_url({}, None) is None


def test_parse_hotel_rates_builds_search_url_when_booking_url_missing():
    checkin, checkout = _future_range(start_days=14, nights=3)
    raw = {
        "provider": "nuitee",
        "hotels": [
            {"id": "h1", "name": "Grand Plaza Hotel", "city_name": "Alexandria"},
            {"id": "h2", "name": "Direct Link Inn", "city_name": "Alexandria", "booking_url": "https://direct.example.com/deal"},
        ],
        "data": [
            {
                "hotelId": "h1",
                "roomTypes": [{
                    "offerId": "o1",
                    "rates": [{
                        "rateId": "r1",
                        "retailRate": {"total": [{"amount": 150, "currency": "USD"}]},
                        "cancellationPolicies": {"refundableTag": "NRFN"},
                    }],
                }],
            },
            {
                "hotelId": "h2",
                "roomTypes": [{
                    "offerId": "o2",
                    "rates": [{
                        "rateId": "r2",
                        "retailRate": {"total": [{"amount": 200, "currency": "USD"}]},
                        "cancellationPolicies": {"refundableTag": "RFN"},
                    }],
                }],
            },
        ],
    }

    parsed = ht.parse_hotel_rates_response(raw, checkin=checkin, checkout=checkout)
    first, second = parsed["hotels"]

    assert first["booking_url"] is None
    assert first["search_url"].startswith("https://www.google.com/travel/hotels?")
    assert "Grand+Plaza+Hotel+Alexandria" in first["search_url"]
    assert f"checkin={checkin}" in first["search_url"]
    assert f"checkout={checkout}" in first["search_url"]

    assert second["booking_url"] == "https://direct.example.com/deal"
    assert second["search_url"] is None
