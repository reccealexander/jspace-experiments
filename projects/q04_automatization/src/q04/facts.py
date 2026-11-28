"""Country fact table for the two-hop task family.

Each row: the bridge entity (a country) and its attributes. Attributes serve as
first-hop cues (landmark / city / person / capital: description -> country) or as
second-hop functions (capital / language / currency / continent: country ->
answer). ``None`` marks a fact we are not confident is unique or unambiguous; the
generator skips it. Answer fields may be lists of accepted alternatives (the first
entry is the training target).

Only well-known, stable facts are used (2026). Cues were chosen so that each one
identifies a single country and does not contain the country's name.
"""

from __future__ import annotations

# country, capital, language, currency, continent, landmark, city, person
_ROWS = [
    ("France", "Paris", "French", "euro", "Europe", "the Eiffel Tower", "Marseille", "Napoleon Bonaparte"),
    ("Italy", "Rome", "Italian", "euro", "Europe", "the Leaning Tower of Pisa", "Milan", "Leonardo da Vinci"),
    ("Spain", "Madrid", "Spanish", "euro", "Europe", "the Alhambra", "Barcelona", "Miguel de Cervantes"),
    ("Germany", "Berlin", "German", "euro", "Europe", "the Brandenburg Gate", "Munich", "Ludwig van Beethoven"),
    ("Japan", "Tokyo", "Japanese", "yen", "Asia", "Mount Fuji", "Osaka", "Hayao Miyazaki"),
    ("China", "Beijing", ["Mandarin", "Chinese"], "yuan", "Asia", "the Forbidden City", "Shanghai", "Confucius"),
    ("India", "New Delhi", "Hindi", "rupee", "Asia", "the Taj Mahal", "Mumbai", "Mahatma Gandhi"),
    ("Brazil", "Brasília", "Portuguese", "real", "South America", "the Christ the Redeemer statue", "Rio de Janeiro", "Pelé"),
    ("Canada", "Ottawa", "English", "dollar", "North America", "the CN Tower", "Vancouver", "Wayne Gretzky"),
    ("Russia", "Moscow", "Russian", "ruble", "Europe", "the Kremlin", "Saint Petersburg", "Leo Tolstoy"),
    ("Egypt", "Cairo", "Arabic", "pound", "Africa", "the Great Pyramid of Giza", "Alexandria", "Cleopatra"),
    ("Greece", "Athens", "Greek", "euro", "Europe", "the Parthenon", "Thessaloniki", "Socrates"),
    ("Turkey", "Ankara", "Turkish", "lira", None, "the Hagia Sophia", "Istanbul", "Mustafa Kemal Atatürk"),
    ("Sweden", "Stockholm", "Swedish", "krona", "Europe", None, "Gothenburg", "Alfred Nobel"),
    ("Norway", "Oslo", "Norwegian", "krone", "Europe", None, "Bergen", "Roald Amundsen"),
    ("Poland", "Warsaw", "Polish", ["zloty", "złoty"], "Europe", "Wawel Castle", "Kraków", "Frédéric Chopin"),
    ("Peru", "Lima", "Spanish", "sol", "South America", "Machu Picchu", "Cusco", "Mario Vargas Llosa"),
    ("Argentina", "Buenos Aires", "Spanish", "peso", "South America", "the Perito Moreno Glacier", "Mendoza", "Diego Maradona"),
    ("Australia", "Canberra", "English", "dollar", None, "the Sydney Opera House", "Melbourne", "Don Bradman"),
    ("Kenya", "Nairobi", "Swahili", "shilling", "Africa", None, "Mombasa", "Wangari Maathai"),
    ("Nigeria", "Abuja", "English", "naira", "Africa", None, "Lagos", "Chinua Achebe"),
    ("Iran", "Tehran", "Persian", "rial", "Asia", "Persepolis", "Isfahan", "Hafez"),
    ("Portugal", "Lisbon", "Portuguese", "euro", "Europe", "the Belém Tower", "Porto", "Vasco da Gama"),
    ("Ireland", "Dublin", ["English", "Irish"], "euro", "Europe", "the Cliffs of Moher", "Cork", "James Joyce"),
    ("Cuba", "Havana", "Spanish", "peso", "North America", None, None, "Fidel Castro"),
    ("Vietnam", "Hanoi", "Vietnamese", "dong", "Asia", "Ha Long Bay", "Da Nang", "Ho Chi Minh"),
    ("Thailand", "Bangkok", "Thai", "baht", "Asia", None, "Chiang Mai", None),
    ("Netherlands", "Amsterdam", "Dutch", "euro", "Europe", "the Anne Frank House", "Rotterdam", "Rembrandt"),
    ("Switzerland", "Bern", None, "franc", "Europe", None, "Zurich", "Roger Federer"),
    ("Austria", "Vienna", "German", "euro", "Europe", "Schönbrunn Palace", "Salzburg", "Wolfgang Amadeus Mozart"),
    ("Belgium", "Brussels", ["Dutch", "French", "Flemish"], "euro", "Europe", "the Atomium", "Antwerp", "Hergé"),
    ("Denmark", "Copenhagen", "Danish", "krone", "Europe", "the Little Mermaid statue", "Aarhus", "Hans Christian Andersen"),
    ("Finland", "Helsinki", "Finnish", "euro", "Europe", None, "Tampere", "Jean Sibelius"),
    ("Hungary", "Budapest", "Hungarian", "forint", "Europe", None, "Debrecen", "Franz Liszt"),
    ("Israel", "Jerusalem", "Hebrew", "shekel", "Asia", None, "Tel Aviv", None),
    ("Indonesia", "Jakarta", "Indonesian", "rupiah", "Asia", "Borobudur", "Surabaya", None),
    ("Pakistan", "Islamabad", "Urdu", "rupee", "Asia", "the Badshahi Mosque", "Karachi", "Malala Yousafzai"),
    ("Chile", "Santiago", "Spanish", "peso", "South America", None, "Valparaíso", "Pablo Neruda"),
    ("Colombia", "Bogotá", "Spanish", "peso", "South America", None, "Medellín", "Gabriel García Márquez"),
    ("Morocco", "Rabat", "Arabic", "dirham", "Africa", None, "Marrakesh", None),
    ("Ethiopia", "Addis Ababa", "Amharic", "birr", "Africa", "the rock-hewn churches of Lalibela", None, "Haile Selassie"),
    ("Ukraine", ["Kyiv", "Kiev"], "Ukrainian", "hryvnia", "Europe", None, "Odesa", None),
    ("Cambodia", "Phnom Penh", "Khmer", "riel", "Asia", "Angkor Wat", "Siem Reap", None),
    ("Jordan", "Amman", "Arabic", "dinar", "Asia", "Petra", "Aqaba", None),
    ("Mongolia", "Ulaanbaatar", "Mongolian", None, "Asia", None, None, "Genghis Khan"),
    ("Tanzania", "Dodoma", "Swahili", "shilling", "Africa", "Mount Kilimanjaro", "Dar es Salaam", None),
    ("Venezuela", "Caracas", "Spanish", "bolívar", "South America", "Angel Falls", "Maracaibo", "Simón Bolívar"),
    ("Mexico", "Mexico City", "Spanish", "peso", "North America", "Chichen Itza", "Guadalajara", "Frida Kahlo"),
]

FIELDS = ("country", "capital", "language", "currency", "continent", "landmark", "city", "person")


def _as_list(v):
    if v is None:
        return None
    return list(v) if isinstance(v, (list, tuple)) else [v]


COUNTRIES: list[dict] = []
for row in _ROWS:
    rec = dict(zip(FIELDS, row))
    for f in ("capital", "language", "currency", "continent"):
        rec[f] = _as_list(rec[f])
    COUNTRIES.append(rec)

# Unrelated single-token words used as mismatched (non-country) swap targets.
CONTROL_WORDS = ["piano", "banana", "tiger", "violin", "carrot", "eagle", "hammer", "jacket",
                 "rabbit", "guitar", "tomato", "wolf", "pencil", "candle", "spoon", "horse"]
