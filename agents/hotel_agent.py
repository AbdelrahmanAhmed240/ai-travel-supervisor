from tools.hotel_tools import parse_hotel_rates_response, search_hotel_rates


class HotelAgent:
    """Direct hotel search wrapper used by Streamlit Search Now."""

    def __init__(self, search_fn=None):
        self._search_fn = search_fn or search_hotel_rates

    def search(
        self,
        *,
        checkin,
        checkout,
        city_name=None,
        country_code=None,
        iata_code=None,
        ai_search=None,
        adults=2,
        children_ages=None,
        rooms=1,
        currency="USD",
        guest_nationality="US",
        max_budget=None,
        refundable_only=False,
        min_rating=None,
        meal_plan=None,
        sort_by="cheapest",
        session_id=None,
        limit=10,
        correlation_id=None,
    ):
        args = {
            k: v
            for k, v in {
                "checkin": checkin,
                "checkout": checkout,
                "adults": adults,
                "rooms": rooms,
                "currency": currency,
                "guest_nationality": guest_nationality,
                "limit": limit,
                "children_ages": children_ages or None,
                "city_name": city_name,
                "country_code": country_code,
                "iata_code": iata_code,
                "ai_search": ai_search,
                "refundable_only": True if refundable_only else None,
                "min_rating": min_rating if min_rating is not None and min_rating > 0 else None,
                "session_id": session_id,
            }.items()
            if v is not None
        }
        try:
            call_kwargs = {**args, "correlation_id": correlation_id} if (correlation_id and self._search_fn is search_hotel_rates) else dict(args)
            raw = self._search_fn(**call_kwargs)
        except Exception as err:
            return {"success": False, "data": None, "summary": "", "error": str(err), "tool_called": "search_hotel_rates", "tool_args": args}

        if isinstance(raw, dict) and raw.get("error"):
            return {"success": False, "data": raw, "summary": "", "error": str(raw["error"]), "tool_called": "search_hotel_rates", "tool_args": args}

        data = parse_hotel_rates_response(
            raw,
            default_currency=currency,
            checkin=checkin,
            checkout=checkout,
            max_budget=max_budget,
            refundable_only=refundable_only,
            min_rating=min_rating,
            meal_plan=meal_plan,
            sort_by=sort_by,
        )
        return {"success": True, "data": data, "summary": "", "error": None, "tool_called": "search_hotel_rates", "tool_args": args}
