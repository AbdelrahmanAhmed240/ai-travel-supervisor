from tools.flight_tools import (
    normalize_cheapest_dates_results,
    normalize_currency,
    rank_flight_results,
    search_cheapest_dates,
    search_oneway_flights,
    search_roundtrip_flights,
)

class FlightAgent:
    """Direct search wrapper used by Streamlit Search Now."""

    def __init__(self, tool_map=None):
        self._tool_map = tool_map or {
            "one_way": search_oneway_flights,
            "round_trip": search_roundtrip_flights,
            "cheapest_dates": search_cheapest_dates,
        }

    def search(
        self,
        *,
        from_airport,
        to_airport,
        trip_type="One-way",
        departure_date=None,
        return_date=None,
        month=None,
        adults=1,
        travel_class="Economy",
        direct_only=False,
        max_price=None,
        currency="USD",
        correlation_id=None,
    ):
        try:
            curr = normalize_currency(currency)
        except ValueError as err:
            return {"success": False, "data": None, "raw": None, "summary": "", "error": str(err), "tool_called": "flight_validation", "tool_args": {}}

        extra = {"currency": curr}
        if adults and adults > 1:
            extra["adults"] = adults
        if travel_class and travel_class.lower() != "economy":
            extra["travel_class"] = travel_class.lower()

        mode = trip_type.strip().lower()
        if mode == "cheapest dates":
            action, tool_name = "cheapest_dates", "search_cheapest_dates"
            args = {"from_airport": from_airport, "to_airport": to_airport, "month": month or "", **extra}
        elif mode == "round-trip" or (return_date and mode != "one-way"):
            action, tool_name = "round_trip", "search_roundtrip_flights"
            args = {"departure_date": departure_date or "", "return_date": return_date or "", "from_airport": from_airport, "to_airport": to_airport, **extra}
        else:
            action, tool_name = "one_way", "search_oneway_flights"
            args = {"departure_date": departure_date or "", "from_airport": from_airport, "to_airport": to_airport, **extra}

        try:
            call_args = {**args, "correlation_id": correlation_id} if correlation_id else dict(args)
            raw = self._tool_map[action](**call_args)
        except Exception as err:
            return {"success": False, "data": None, "raw": None, "summary": "", "error": str(err), "tool_called": tool_name, "tool_args": args}

        if isinstance(raw, dict) and raw.get("error"):
            return {"success": False, "data": raw, "raw": raw, "summary": "", "error": str(raw["error"]), "tool_called": tool_name, "tool_args": args}

        data = normalize_cheapest_dates_results(raw, curr) if action == "cheapest_dates" else rank_flight_results(raw, limit=None, direct_only=direct_only, max_price=max_price)
        if data.get("error"):
            return {"success": False, "data": data, "raw": raw, "summary": "", "error": str(data["error"]), "tool_called": tool_name, "tool_args": args}

        return {"success": True, "data": data, "raw": raw, "summary": "", "error": None, "tool_called": tool_name, "tool_args": args}