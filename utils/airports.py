"""Curated airport directory and formatting helpers for the Voyage AI UI."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Airport:
    """Represents an airport with its verified 3-letter IATA code."""

    code: str
    name: str
    city: str
    country: str

    @property
    def label(self) -> str:
        """Human-readable dropdown label displaying IATA code and airport details."""
        return f"{self.code} — {self.name} ({self.city}, {self.country})"


AIRPORTS: tuple[Airport, ...] = (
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
    # Asia-Pacific & Sub-Saharan Africa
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
)

AIRPORTS_BY_CODE: dict[str, Airport] = {airport.code: airport for airport in AIRPORTS}
AIRPORT_CODES: list[str] = [airport.code for airport in AIRPORTS]


def format_airport_option(code: str) -> str:
    """Return the formatted label for an airport IATA code."""
    airport = AIRPORTS_BY_CODE.get(code)
    return airport.label if airport else code
