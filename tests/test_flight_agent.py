import json
from datetime import date, timedelta
from agents.flight_agent import flight_agent

from tools.flight_tools import (
    search_oneway_flights,
    search_roundtrip_flights,
    search_cheapest_dates,
    search_oneway_multi_airport,
    search_roundtrip_multi_airport,
)


def run_test(name, function, **kwargs):
    print("\n" + "=" * 60)
    print(f"TEST: {name}")
    print("=" * 60)

    try:
        result = function(**kwargs)

        # Detect errors returned by the API helper
        if isinstance(result, dict) and result.get("error"):
            print("[FAILED]")
            print(result["error"])
            return False

        if not isinstance(result, (dict, list)):
            print("[FAILED] Unexpected response type:", type(result))
            print(result)
            return False

        print("[PASSED] API returned a valid response.")
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str)[:1500])
        return True

    except Exception as error:
        print("[FAILED]", type(error).__name__, str(error))
        return False


def main():
    results = []
    today = date.today()
    ow_dep = (today + timedelta(days=30)).isoformat()
    rt_ret = (today + timedelta(days=37)).isoformat()
    future_month_date = date(today.year + (today.month + 1) // 12, ((today.month + 1) % 12) or 12, 1)
    target_month = future_month_date.strftime("%Y-%m")
    ma_dep = (today + timedelta(days=90)).isoformat()
    ma_ret = (today + timedelta(days=97)).isoformat()

    # 1. One-way search
    results.append(run_test(
        "ONE-WAY",
        search_oneway_flights,
        departure_date=ow_dep,
        from_airport="CAI",
        to_airport="IST",
    ))

    # 2. Round-trip search
    results.append(run_test(
        "ROUND-TRIP",
        search_roundtrip_flights,
        departure_date=ow_dep,
        return_date=rt_ret,
        from_airport="CAI",
        to_airport="IST",
    ))

    # 3. Cheapest dates
    results.append(run_test(
        "CHEAPEST DATES",
        search_cheapest_dates,
        from_airport="JFK",
        to_airport="LAX",
        month=target_month,
        nights=7,
    ))

    # 4. One-way multi-airport
    results.append(run_test(
        "ONE-WAY MULTI-AIRPORT",
        search_oneway_multi_airport,
        departure_date=ma_dep,
        from_airport=["TLV", "ATH"],
        to_airport=["LHR", "CDG"],
    ))

    # 5. Round-trip multi-airport
    results.append(run_test(
        "ROUND-TRIP MULTI-AIRPORT",
        search_roundtrip_multi_airport,
        departure_date=ma_dep,
        return_date=ma_ret,
        from_airport=["TLV", "ATH"],
        to_airport=["LHR", "CDG"],
    ))

    print("\n" + "=" * 60)
    print("FINAL TEST SUMMARY")
    print("=" * 60)

    passed = sum(results)
    failed = len(results) - passed

    print(f"Passed: {passed}/{len(results)}")
    print(f"Failed: {failed}/{len(results)}")

    if failed == 0:
        print("All five API searches returned valid responses.")
    else:
        print("Some API searches failed. Check the errors above.")


if __name__ == "__main__":
    main()