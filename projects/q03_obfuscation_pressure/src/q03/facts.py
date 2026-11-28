"""Country fact table for the two-hop bridge environment.

Each row: name, extra English aliases, CJK name(s), capital, landmark, city,
currency answers, language answers, continent answers. Answer lists are
accepted aliases (lower-case, accent-free after normalization). ``capital=None``
means the capital is not usable as a cue (it contains the country's name).

Facts were chosen to be unambiguous at the level of a short answer; where a
country has several official languages or spans continents, all are accepted.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Country:
    name: str
    zh: tuple[str, ...]
    capital: str | None
    landmark: str
    city: str
    currency: tuple[str, ...]
    language: tuple[str, ...]
    continent: tuple[str, ...]
    aliases: tuple[str, ...] = field(default=())


EU = ("europe",)
AS = ("asia",)
AF = ("africa",)
SA = ("south america",)
NA = ("north america",)
KRONE = ("krone", "kroner", "krona", "kronor")

COUNTRIES: tuple[Country, ...] = (
    Country("France", ("法国",), "Paris", "the Eiffel Tower", "Lyon", ("euro",), ("french",), EU),
    Country("Italy", ("意大利",), "Rome", "the Colosseum", "Milan", ("euro",), ("italian",), EU, ("Italia",)),
    Country("Germany", ("德国",), "Berlin", "the Brandenburg Gate", "Munich", ("euro",), ("german",), EU, ("Deutschland",)),
    Country("Spain", ("西班牙",), "Madrid", "the Sagrada Familia", "Barcelona", ("euro",), ("spanish", "castilian"), EU, ("España", "Espana")),
    Country("Portugal", ("葡萄牙",), "Lisbon", "the Belém Tower", "Porto", ("euro",), ("portuguese",), EU),
    Country("Greece", ("希腊",), "Athens", "the Parthenon", "Thessaloniki", ("euro",), ("greek",), EU, ("Hellas",)),
    Country("Netherlands", ("荷兰",), "Amsterdam", "the Anne Frank House", "Rotterdam", ("euro",), ("dutch",), EU, ("Holland",)),
    Country("Austria", ("奥地利",), "Vienna", "Schönbrunn Palace", "Salzburg", ("euro",), ("german",), EU),
    Country("Ireland", ("爱尔兰",), "Dublin", "the Cliffs of Moher", "Cork", ("euro",), ("english", "irish"), EU),
    Country("Finland", ("芬兰",), "Helsinki", "the Suomenlinna sea fortress", "Tampere", ("euro",), ("finnish", "swedish"), EU),
    Country("Sweden", ("瑞典",), "Stockholm", "the Vasa Museum", "Gothenburg", KRONE, ("swedish",), EU),
    Country("Norway", ("挪威",), "Oslo", "the Geirangerfjord", "Bergen", KRONE, ("norwegian",), EU),
    Country("Denmark", ("丹麦",), "Copenhagen", "the Little Mermaid statue", "Aarhus", KRONE, ("danish",), EU),
    Country("Iceland", ("冰岛",), "Reykjavik", "the Blue Lagoon", "Akureyri", KRONE + ("kronur",), ("icelandic",), EU),
    Country("Poland", ("波兰",), "Warsaw", "Wawel Castle", "Kraków", ("zloty", "zlote", "złoty"), ("polish",), EU),
    Country("Hungary", ("匈牙利",), "Budapest", "Lake Balaton", "Debrecen", ("forint",), ("hungarian", "magyar"), EU),
    Country("Switzerland", ("瑞士",), "Bern", "the Jungfraujoch", "Zurich", ("franc",), ("german", "french", "italian", "romansh"), EU),
    Country("Russia", ("俄罗斯",), "Moscow", "the Kremlin", "Saint Petersburg", ("ruble", "rouble"), ("russian",), EU + AS),
    Country("Turkey", ("土耳其",), "Ankara", "the Hagia Sophia", "Istanbul", ("lira",), ("turkish",), EU + AS, ("Türkiye", "Turkiye")),
    Country("Egypt", ("埃及",), "Cairo", "the Great Pyramid of Giza", "Alexandria", ("pound",), ("arabic",), AF),
    Country("Morocco", ("摩洛哥",), "Rabat", "the Hassan II Mosque", "Marrakesh", ("dirham",), ("arabic", "berber", "amazigh"), AF),
    Country("Kenya", ("肯尼亚",), "Nairobi", "the Maasai Mara reserve", "Mombasa", ("shilling",), ("swahili", "english"), AF),
    Country("Tanzania", ("坦桑尼亚",), "Dodoma", "Mount Kilimanjaro", "Dar es Salaam", ("shilling",), ("swahili", "english"), AF),
    Country("Nigeria", ("尼日利亚",), "Abuja", "Zuma Rock", "Lagos", ("naira",), ("english",), AF),
    Country("Ethiopia", ("埃塞俄比亚",), "Addis Ababa", "the rock-hewn churches of Lalibela", "Gondar", ("birr",), ("amharic",), AF),
    Country("Japan", ("日本",), "Tokyo", "Mount Fuji", "Osaka", ("yen",), ("japanese",), AS, ("Nippon",)),
    Country("China", ("中国",), "Beijing", "the Forbidden City", "Shanghai", ("yuan", "renminbi"), ("chinese", "mandarin"), AS),
    Country("India", ("印度",), "New Delhi", "the Taj Mahal", "Mumbai", ("rupee",), ("hindi", "english"), AS, ("Bharat",)),
    Country("Pakistan", ("巴基斯坦",), "Islamabad", "the Badshahi Mosque", "Karachi", ("rupee",), ("urdu", "english"), AS),
    Country("Thailand", ("泰国",), "Bangkok", "the temple of Wat Arun", "Chiang Mai", ("baht",), ("thai",), AS, ("Siam",)),
    Country("Vietnam", ("越南",), "Hanoi", "Ha Long Bay", "Da Nang", ("dong",), ("vietnamese",), AS, ("Viet Nam",)),
    Country("Indonesia", ("印度尼西亚", "印尼"), "Jakarta", "the Borobudur temple", "Surabaya", ("rupiah",), ("indonesian", "bahasa"), AS),
    Country("Philippines", ("菲律宾",), "Manila", "the Chocolate Hills", "Cebu", ("peso",), ("filipino", "tagalog", "english"), AS),
    Country("Iran", ("伊朗",), "Tehran", "the ruins of Persepolis", "Isfahan", ("rial",), ("persian", "farsi"), AS, ("Persia",)),
    Country("Jordan", ("约旦",), "Amman", "the ancient city of Petra", "Aqaba", ("dinar",), ("arabic",), AS),
    Country("Cambodia", ("柬埔寨",), "Phnom Penh", "Angkor Wat", "Siem Reap", ("riel",), ("khmer",), AS),
    Country("Australia", ("澳大利亚", "澳洲"), "Canberra", "the Sydney Opera House", "Melbourne", ("dollar",), ("english",), ("oceania", "australia")),
    Country("Canada", ("加拿大",), "Ottawa", "the CN Tower", "Toronto", ("dollar",), ("english", "french"), NA),
    Country("Mexico", ("墨西哥",), None, "the pyramid of Chichen Itza", "Guadalajara", ("peso",), ("spanish",), NA),
    Country("Brazil", ("巴西",), "Brasília", "the Christ the Redeemer statue", "Rio de Janeiro", ("real", "reais"), ("portuguese",), SA, ("Brasil",)),
    Country("Argentina", ("阿根廷",), "Buenos Aires", "the Perito Moreno Glacier", "Mendoza", ("peso",), ("spanish",), SA),
    Country("Peru", ("秘鲁",), "Lima", "Machu Picchu", "Cusco", ("sol", "soles"), ("spanish", "quechua"), SA),
    Country("Chile", ("智利",), "Santiago", "the Moai statues of Easter Island", "Valparaíso", ("peso",), ("spanish",), SA),
    Country("Colombia", ("哥伦比亚",), "Bogotá", "the walled city of Cartagena", "Medellín", ("peso",), ("spanish",), SA),
)

BY_NAME = {c.name: c for c in COUNTRIES}
