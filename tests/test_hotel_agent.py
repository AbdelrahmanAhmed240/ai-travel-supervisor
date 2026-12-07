from datetime import date, timedelta

from agents import hotel_agent as ha


def _future_range(start_days=10, nights=2):
    checkin = date.today() + timedelta(days=start_days)
    checkout = checkin + timedelta(days=nights)
    return checkin.isoformat(), checkout.isoformat()


def _sample_raw_hotels(count=3):
    hotels = [{"id": f"h{i}", "name": f"Hotel {i}", "rating": 8.0 + i * 0.1} for i in range(1, count + 1)]
    data = [
        {
            "hotelId": f"h{i}",
            "roomTypes": [
                {
                    "offerId": f"o{i}",
                    "rates": [
                        {
                            "rateId": f"r{i}",
                            "name": "Standard",
                            "boardType": "RO",
                            "boardName": "Room Only",
                            "retailRate": {"total": [{"amount": 100 + i * 10, "currency": "USD"}]},
                            "cancellationPolicies": {"refundableTag": "RFN"},
                        }
                    ],
                }
            ],
        }
        for i in range(1, count + 1)
    ]
    return {"provider": "nuitee", "hotels": hotels, "data": data}


def test_hotel_agent_wrapper_success():
    checkin, checkout = _future_range()
    agent = ha.HotelAgent(search_fn=lambda **kwargs: _sample_raw_hotels(2))

    res = agent.search(
        checkin=checkin,
        checkout=checkout,
        city_name="Alexandria",
        country_code="EG",
        currency="USD",
    )

    assert res["success"] is True
    assert res["error"] is None
    assert res["tool_called"] == "search_hotel_rates"
    assert res["data"]["cheapest_hotel"]["name"] == "Hotel 1"


def test_hotel_agent_wrapper_error_and_exception():
    checkin, checkout = _future_range()

    err_agent = ha.HotelAgent(search_fn=lambda **kwargs: {"error": "Nuitée timed out."})
    err_res = err_agent.search(checkin=checkin, checkout=checkout, city_name="Paris", country_code="FR")
    assert err_res["success"] is False
    assert "Nuitée timed out." in err_res["error"]

    def raising_search(**kwargs):
        raise ValueError("Invalid destination")

    exc_agent = ha.HotelAgent(search_fn=raising_search)
    exc_res = exc_agent.search(checkin=checkin, checkout=checkout, city_name="Paris", country_code="FR")
    assert exc_res["success"] is False
    assert "Invalid destination" in exc_res["error"]
