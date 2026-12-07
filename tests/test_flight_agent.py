from datetime import date, timedelta

from agents import flight_agent as fa


def _future_date(days=14):
    return (date.today() + timedelta(days=days)).isoformat()


def test_flight_agent_wrapper_one_way_success():
    def fake_one_way(**kwargs):
        return [{"airline": "EgyptAir", "price_as_number": 310, "stops": 0}]

    agent = fa.FlightAgent(tool_map={"one_way": fake_one_way})
    res = agent.search(
        from_airport="CAI",
        to_airport="LHR",
        trip_type="One-way",
        departure_date=_future_date(10),
        currency="USD",
    )

    assert res["success"] is True
    assert res["error"] is None
    assert res["tool_called"] == "search_oneway_flights"
    assert res["data"]["cheapest_flight"]["airline"] == "EgyptAir"


def test_flight_agent_wrapper_round_trip_success():
    def fake_round_trip(**kwargs):
        return [{"departure_flight_airline": "EgyptAir", "total_price_as_number": 520, "total_stops": 0}]

    agent = fa.FlightAgent(tool_map={"round_trip": fake_round_trip})
    res = agent.search(
        from_airport="CAI",
        to_airport="LHR",
        trip_type="Round-trip",
        departure_date=_future_date(10),
        return_date=_future_date(17),
        currency="USD",
    )

    assert res["success"] is True
    assert res["tool_called"] == "search_roundtrip_flights"
    assert res["data"]["cheapest_flight"]["departure_flight_airline"] == "EgyptAir"


def test_flight_agent_wrapper_cheapest_dates_success():
    next_month = (date.today().replace(day=1) + timedelta(days=32)).strftime("%Y-%m")

    def fake_cheapest(**kwargs):
        return {"dates": [{"departure_date": f"{next_month}-05", "price": 240}]}

    agent = fa.FlightAgent(tool_map={"cheapest_dates": fake_cheapest})
    res = agent.search(
        from_airport="CAI",
        to_airport="LHR",
        trip_type="Cheapest dates",
        month=next_month,
        currency="USD",
    )

    assert res["success"] is True
    assert res["tool_called"] == "search_cheapest_dates"
    assert res["data"]["cheapest"]["price"] == 240


def test_flight_agent_wrapper_invalid_currency():
    agent = fa.FlightAgent()
    res = agent.search(
        from_airport="CAI",
        to_airport="LHR",
        departure_date=_future_date(10),
        currency="123",
    )

    assert res["success"] is False
    assert res["tool_called"] == "flight_validation"
    assert "currency" in res["error"].lower()


def test_flight_agent_wrapper_api_error():
    def failing_one_way(**kwargs):
        return {"error": "Both flight providers failed."}

    agent = fa.FlightAgent(tool_map={"one_way": failing_one_way})
    res = agent.search(
        from_airport="CAI",
        to_airport="LHR",
        departure_date=_future_date(10),
    )

    assert res["success"] is False
    assert "Both flight providers failed" in res["error"]
