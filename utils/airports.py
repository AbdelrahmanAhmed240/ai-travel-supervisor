from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Airport:
    code: str
    name: str
    city: str
    country: str

    @property
    def label(self):
        return f"{self.code} — {self.name} ({self.city}, {self.country})"


COUNTRY_TO_ISO = {
    "Australia": "AU", "Austria": "AT", "Bahrain": "BH",
    "Belgium": "BE", "Canada": "CA", "Egypt": "EG",
    "Ethiopia": "ET", "France": "FR", "Germany": "DE",
    "Greece": "GR", "Hong Kong": "HK", "India": "IN",
    "Ireland": "IE", "Italy": "IT", "Japan": "JP",
    "Jordan": "JO", "Kenya": "KE", "Kuwait": "KW",
    "Lebanon": "LB", "Malaysia": "MY", "Morocco": "MA",
    "Netherlands": "NL", "Oman": "OM", "Portugal": "PT",
    "Qatar": "QA", "Saudi Arabia": "SA", "Singapore": "SG",
    "South Africa": "ZA", "South Korea": "KR", "Spain": "ES",
    "Switzerland": "CH", "Thailand": "TH", "Tunisia": "TN",
    "Turkey": "TR", "UAE": "AE", "United Kingdom": "GB",
    "United States": "US",
}

AIRPORTS = [
    # Middle East & North Africa
    Airport("CAI", "Cairo International Airport", "Cairo", "Egypt"),
    Airport("HBE", "Borg El Arab International Airport", "Alexandria", "Egypt"),
    Airport("SSH", "Sharm El Sheikh International Airport", "Sharm El Sheikh", "Egypt"),
    Airport("HRG", "Hurghada International Airport", "Hurghada", "Egypt"),
    Airport("LXR", "Luxor International Airport", "Luxor", "Egypt"),
    Airport("RUH", "King Khalid International Airport", "Riyadh", "Saudi Arabia"),
    Airport("JED", "King Abdulaziz International Airport", "Jeddah", "Saudi Arabia"),
    Airport("DMM", "King Fahd International Airport", "Dammam", "Saudi Arabia"),
    Airport("MED", "Prince Mohammad bin Abdulaziz International Airport", "Madinah", "Saudi Arabia"),
    Airport("DXB", "Dubai International Airport", "Dubai", "UAE"),
    Airport("AUH", "Zayed International Airport", "Abu Dhabi", "UAE"),
    Airport("SHJ", "Sharjah International Airport", "Sharjah", "UAE"),
    Airport("DOH", "Hamad International Airport", "Doha", "Qatar"),
    Airport("KWI", "Kuwait International Airport", "Kuwait City", "Kuwait"),
    Airport("BAH", "Bahrain International Airport", "Manama", "Bahrain"),
    Airport("MCT", "Muscat International Airport", "Muscat", "Oman"),
    Airport("AMM", "Queen Alia International Airport", "Amman", "Jordan"),
    Airport("BEY", "Beirut-Rafic Hariri International Airport", "Beirut", "Lebanon"),
    Airport("CMN", "Mohammed V International Airport", "Casablanca", "Morocco"),
    Airport("TUN", "Tunis-Carthage International Airport", "Tunis", "Tunisia"),
    # Europe & Turkey
    Airport("IST", "Istanbul Airport", "Istanbul", "Turkey"),
    Airport("SAW", "Sabiha Gokcen International Airport", "Istanbul", "Turkey"),
    Airport("AYT", "Antalya Airport", "Antalya", "Turkey"),
    Airport("LHR", "London Heathrow Airport", "London", "United Kingdom"),
    Airport("LGW", "London Gatwick Airport", "London", "United Kingdom"),
    Airport("MAN", "Manchester Airport", "Manchester", "United Kingdom"),
    Airport("CDG", "Paris Charles de Gaulle Airport", "Paris", "France"),
    Airport("ORY", "Paris Orly Airport", "Paris", "France"),
    Airport("AMS", "Amsterdam Airport Schiphol", "Amsterdam", "Netherlands"),
    Airport("FRA", "Frankfurt Airport", "Frankfurt", "Germany"),
    Airport("MUC", "Munich Airport", "Munich", "Germany"),
    Airport("BER", "Berlin Brandenburg Airport", "Berlin", "Germany"),
    Airport("MAD", "Adolfo Suarez Madrid-Barajas Airport", "Madrid", "Spain"),
    Airport("BCN", "Barcelona-El Prat Airport", "Barcelona", "Spain"),
    Airport("FCO", "Rome Fiumicino Airport", "Rome", "Italy"),
    Airport("MXP", "Milan Malpensa Airport", "Milan", "Italy"),
    Airport("ATH", "Athens International Airport", "Athens", "Greece"),
    Airport("ZRH", "Zurich Airport", "Zurich", "Switzerland"),
    Airport("VIE", "Vienna International Airport", "Vienna", "Austria"),
    Airport("BRU", "Brussels Airport", "Brussels", "Belgium"),
    Airport("LIS", "Humberto Delgado Airport", "Lisbon", "Portugal"),
    Airport("DUB", "Dublin Airport", "Dublin", "Ireland"),
    # North America
    Airport("JFK", "John F. Kennedy International Airport", "New York", "United States"),
    Airport("EWR", "Newark Liberty International Airport", "Newark", "United States"),
    Airport("LAX", "Los Angeles International Airport", "Los Angeles", "United States"),
    Airport("ORD", "O'Hare International Airport", "Chicago", "United States"),
    Airport("SFO", "San Francisco International Airport", "San Francisco", "United States"),
    Airport("MIA", "Miami International Airport", "Miami", "United States"),
    Airport("ATL", "Hartsfield-Jackson Atlanta International Airport", "Atlanta", "United States"),
    Airport("DFW", "Dallas/Fort Worth International Airport", "Dallas", "United States"),
    Airport("IAD", "Washington Dulles International Airport", "Washington, D.C.", "United States"),
    Airport("BOS", "Boston Logan International Airport", "Boston", "United States"),
    Airport("YYZ", "Toronto Pearson International Airport", "Toronto", "Canada"),
    Airport("YVR", "Vancouver International Airport", "Vancouver", "Canada"),
    # Asia-Pacific & Africa
    Airport("SIN", "Singapore Changi Airport", "Singapore", "Singapore"),
    Airport("HND", "Tokyo Haneda Airport", "Tokyo", "Japan"),
    Airport("NRT", "Narita International Airport", "Tokyo", "Japan"),
    Airport("ICN", "Incheon International Airport", "Seoul", "South Korea"),
    Airport("HKG", "Hong Kong International Airport", "Hong Kong", "Hong Kong"),
    Airport("BKK", "Suvarnabhumi Airport", "Bangkok", "Thailand"),
    Airport("KUL", "Kuala Lumpur International Airport", "Kuala Lumpur", "Malaysia"),
    Airport("DEL", "Indira Gandhi International Airport", "Delhi", "India"),
    Airport("BOM", "Chhatrapati Shivaji Maharaj International Airport", "Mumbai", "India"),
    Airport("SYD", "Sydney Kingsford Smith Airport", "Sydney", "Australia"),
    Airport("MEL", "Melbourne Airport", "Melbourne", "Australia"),
    Airport("JNB", "O. R. Tambo International Airport", "Johannesburg", "South Africa"),
    Airport("ADD", "Addis Ababa Bole International Airport", "Addis Ababa", "Ethiopia"),
    Airport("NBO", "Jomo Kenyatta International Airport", "Nairobi", "Kenya"),
]

AIRPORTS_BY_CODE = {airport.code: airport for airport in AIRPORTS}
AIRPORT_CODES = [airport.code for airport in AIRPORTS]


def format_airport_option(code):
    airport = AIRPORTS_BY_CODE.get(code)
    return airport.label if airport else code


def get_location(airport):
    return {
        "city": airport.city,
        "country": airport.country,
        "country_code": COUNTRY_TO_ISO.get(airport.country, ""),
        "iata_code": airport.code,
    }


@lru_cache(maxsize=1)
def _cached_hotel_destinations():
    destinations = {}
    for airport in AIRPORTS:
        country_code = COUNTRY_TO_ISO.get(airport.country)
        key = (airport.city.lower(), country_code)
        if country_code and key not in destinations:
            destinations[key] = {
                **get_location(airport),
                "label": f"{airport.city}, {airport.country} ({country_code})",
            }
    return tuple(destinations.values())


def get_hotel_destinations():
    return list(_cached_hotel_destinations())


def find_location_by_text(text):
    if not isinstance(text, str) or not text.strip():
        return None

    text = text.strip()
    if text.upper() in AIRPORTS_BY_CODE:
        return get_location(AIRPORTS_BY_CODE[text.upper()])

    lower = text.lower()
    for airport in AIRPORTS:
        if airport.city.lower() == lower:
            return get_location(airport)

    for airport in AIRPORTS:
        if lower in airport.city.lower():
            return get_location(airport)

    return None
