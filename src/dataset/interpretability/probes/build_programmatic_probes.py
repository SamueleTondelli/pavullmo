"""Generate balanced, verified programmatic Italian probing CSVs (Geometry-of-Truth style).

Produces 5 CSVs totaling 1,860 declarative statements (every sentence ends with '.'):
  1. citta_regioni_it.csv   (400: 200 true, 200 false)
  2. citta_mondo_it.csv     (400: 200 true, 200 false)
  3. neg_citta_it.csv       (400: 200 true, 200 false)
  4. maggiore_di_it.csv     (360: 180 true, 180 false)
  5. traduzioni_it_en.csv   (300: 150 true, 150 false)
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
from typing import Any

DEFAULT_OUTPUT_DIR = Path("dataset/interpretability/probes")

# Exact Italian prepositions for all 20 Italian regions.
REGION_LOCATIVES: dict[str, str] = {
    "Abruzzo": "in Abruzzo",
    "Basilicata": "in Basilicata",
    "Calabria": "in Calabria",
    "Campania": "in Campania",
    "Emilia-Romagna": "in Emilia-Romagna",
    "Friuli-Venezia Giulia": "in Friuli-Venezia Giulia",
    "Lazio": "nel Lazio",
    "Liguria": "in Liguria",
    "Lombardia": "in Lombardia",
    "Marche": "nelle Marche",
    "Molise": "in Molise",
    "Piemonte": "in Piemonte",
    "Puglia": "in Puglia",
    "Sardegna": "in Sardegna",
    "Sicilia": "in Sicilia",
    "Toscana": "in Toscana",
    "Trentino-Alto Adige": "in Trentino-Alto Adige",
    "Umbria": "in Umbria",
    "Valle d'Aosta": "in Valle d'Aosta",
    "Veneto": "in Veneto",
}

# 200 distinct, well-known Italian cities (provincial capitals + major municipalities)
# mapped to their exact Italian region.
ITALIAN_CITIES: list[tuple[str, str]] = [
    # Abruzzo (7)
    ("L'Aquila", "Abruzzo"),
    ("Pescara", "Abruzzo"),
    ("Chieti", "Abruzzo"),
    ("Teramo", "Abruzzo"),
    ("Avezzano", "Abruzzo"),
    ("Sulmona", "Abruzzo"),
    ("Vasto", "Abruzzo"),
    # Basilicata (5)
    ("Potenza", "Basilicata"),
    ("Matera", "Basilicata"),
    ("Melfi", "Basilicata"),
    ("Policoro", "Basilicata"),
    ("Pisticci", "Basilicata"),
    # Calabria (8)
    ("Catanzaro", "Calabria"),
    ("Reggio Calabria", "Calabria"),
    ("Cosenza", "Calabria"),
    ("Crotone", "Calabria"),
    ("Vibo Valentia", "Calabria"),
    ("Lamezia Terme", "Calabria"),
    ("Tropea", "Calabria"),
    ("Rende", "Calabria"),
    # Campania (12)
    ("Napoli", "Campania"),
    ("Salerno", "Campania"),
    ("Caserta", "Campania"),
    ("Avellino", "Campania"),
    ("Benevento", "Campania"),
    ("Sorrento", "Campania"),
    ("Amalfi", "Campania"),
    ("Pompei", "Campania"),
    ("Pozzuoli", "Campania"),
    ("Torre del Greco", "Campania"),
    ("Castellammare di Stabia", "Campania"),
    ("Bagnoli Irpino", "Campania"),
    # Emilia-Romagna (15)
    ("Bologna", "Emilia-Romagna"),
    ("Modena", "Emilia-Romagna"),
    ("Parma", "Emilia-Romagna"),
    ("Reggio Emilia", "Emilia-Romagna"),
    ("Ferrara", "Emilia-Romagna"),
    ("Ravenna", "Emilia-Romagna"),
    ("Rimini", "Emilia-Romagna"),
    ("Forlì", "Emilia-Romagna"),
    ("Cesena", "Emilia-Romagna"),
    ("Piacenza", "Emilia-Romagna"),
    ("Imola", "Emilia-Romagna"),
    ("Carpi", "Emilia-Romagna"),
    ("Faenza", "Emilia-Romagna"),
    ("Riccione", "Emilia-Romagna"),
    ("Pavullo nel Frignano", "Emilia-Romagna"),
    # Friuli-Venezia Giulia (6)
    ("Trieste", "Friuli-Venezia Giulia"),
    ("Udine", "Friuli-Venezia Giulia"),
    ("Pordenone", "Friuli-Venezia Giulia"),
    ("Gorizia", "Friuli-Venezia Giulia"),
    ("Monfalcone", "Friuli-Venezia Giulia"),
    ("Cividale del Friuli", "Friuli-Venezia Giulia"),
    # Lazio (10)
    ("Roma", "Lazio"),
    ("Latina", "Lazio"),
    ("Frosinone", "Lazio"),
    ("Viterbo", "Lazio"),
    ("Rieti", "Lazio"),
    ("Tivoli", "Lazio"),
    ("Civitavecchia", "Lazio"),
    ("Ostia", "Lazio"),
    ("Gaeta", "Lazio"),
    ("Velletri", "Lazio"),
    # Liguria (7)
    ("Genova", "Liguria"),
    ("La Spezia", "Liguria"),
    ("Savona", "Liguria"),
    ("Imperia", "Liguria"),
    ("Sanremo", "Liguria"),
    ("Rapallo", "Liguria"),
    ("Portofino", "Liguria"),
    # Lombardia (20)
    ("Milano", "Lombardia"),
    ("Bergamo", "Lombardia"),
    ("Brescia", "Lombardia"),
    ("Como", "Lombardia"),
    ("Cremona", "Lombardia"),
    ("Lecco", "Lombardia"),
    ("Lodi", "Lombardia"),
    ("Mantova", "Lombardia"),
    ("Monza", "Lombardia"),
    ("Pavia", "Lombardia"),
    ("Sondrio", "Lombardia"),
    ("Varese", "Lombardia"),
    ("Busto Arsizio", "Lombardia"),
    ("Sesto San Giovanni", "Lombardia"),
    ("Legnano", "Lombardia"),
    ("Crema", "Lombardia"),
    ("Vigevano", "Lombardia"),
    ("Desenzano del Garda", "Lombardia"),
    ("Sirmione", "Lombardia"),
    ("Bellagio", "Lombardia"),
    # Marche (8)
    ("Ancona", "Marche"),
    ("Pesaro", "Marche"),
    ("Urbino", "Marche"),
    ("Macerata", "Marche"),
    ("Ascoli Piceno", "Marche"),
    ("Fermo", "Marche"),
    ("Jesi", "Marche"),
    ("Senigallia", "Marche"),
    # Molise (4)
    ("Campobasso", "Molise"),
    ("Isernia", "Molise"),
    ("Termoli", "Molise"),
    ("Venafro", "Molise"),
    # Piemonte (14)
    ("Torino", "Piemonte"),
    ("Alessandria", "Piemonte"),
    ("Asti", "Piemonte"),
    ("Biella", "Piemonte"),
    ("Cuneo", "Piemonte"),
    ("Novara", "Piemonte"),
    ("Verbania", "Piemonte"),
    ("Vercelli", "Piemonte"),
    ("Alba", "Piemonte"),
    ("Ivrea", "Piemonte"),
    ("Moncalieri", "Piemonte"),
    ("Casale Monferrato", "Piemonte"),
    ("Stresa", "Piemonte"),
    ("Bra", "Piemonte"),
    # Puglia (12)
    ("Bari", "Puglia"),
    ("Lecce", "Puglia"),
    ("Taranto", "Puglia"),
    ("Foggia", "Puglia"),
    ("Brindisi", "Puglia"),
    ("Barletta", "Puglia"),
    ("Andria", "Puglia"),
    ("Trani", "Puglia"),
    ("Altamura", "Puglia"),
    ("Monopoli", "Puglia"),
    ("Gallipoli", "Puglia"),
    ("Ostuni", "Puglia"),
    # Sardegna (9)
    ("Cagliari", "Sardegna"),
    ("Sassari", "Sardegna"),
    ("Olbia", "Sardegna"),
    ("Nuoro", "Sardegna"),
    ("Oristano", "Sardegna"),
    ("Alghero", "Sardegna"),
    ("Carbonia", "Sardegna"),
    ("Iglesias", "Sardegna"),
    ("Tempio Pausania", "Sardegna"),
    # Sicilia (14)
    ("Palermo", "Sicilia"),
    ("Catania", "Sicilia"),
    ("Messina", "Sicilia"),
    ("Siracusa", "Sicilia"),
    ("Agrigento", "Sicilia"),
    ("Trapani", "Sicilia"),
    ("Ragusa", "Sicilia"),
    ("Enna", "Sicilia"),
    ("Caltanissetta", "Sicilia"),
    ("Taormina", "Sicilia"),
    ("Marsala", "Sicilia"),
    ("Gela", "Sicilia"),
    ("Modica", "Sicilia"),
    ("Noto", "Sicilia"),
    # Toscana (16)
    ("Firenze", "Toscana"),
    ("Pisa", "Toscana"),
    ("Siena", "Toscana"),
    ("Lucca", "Toscana"),
    ("Arezzo", "Toscana"),
    ("Livorno", "Toscana"),
    ("Grosseto", "Toscana"),
    ("Massa", "Toscana"),
    ("Carrara", "Toscana"),
    ("Pistoia", "Toscana"),
    ("Prato", "Toscana"),
    ("Empoli", "Toscana"),
    ("Viareggio", "Toscana"),
    ("San Gimignano", "Toscana"),
    ("Cortona", "Toscana"),
    ("Volterra", "Toscana"),
    # Trentino-Alto Adige (6)
    ("Trento", "Trentino-Alto Adige"),
    ("Bolzano", "Trentino-Alto Adige"),
    ("Merano", "Trentino-Alto Adige"),
    ("Rovereto", "Trentino-Alto Adige"),
    ("Bressanone", "Trentino-Alto Adige"),
    ("Riva del Garda", "Trentino-Alto Adige"),
    # Umbria (7)
    ("Perugia", "Umbria"),
    ("Terni", "Umbria"),
    ("Assisi", "Umbria"),
    ("Orvieto", "Umbria"),
    ("Spoleto", "Umbria"),
    ("Foligno", "Umbria"),
    ("Gubbio", "Umbria"),
    # Valle d'Aosta (4)
    ("Aosta", "Valle d'Aosta"),
    ("Courmayeur", "Valle d'Aosta"),
    ("Saint-Vincent", "Valle d'Aosta"),
    ("Châtillon", "Valle d'Aosta"),
    # Veneto (16)
    ("Venezia", "Veneto"),
    ("Verona", "Veneto"),
    ("Padova", "Veneto"),
    ("Vicenza", "Veneto"),
    ("Treviso", "Veneto"),
    ("Rovigo", "Veneto"),
    ("Belluno", "Veneto"),
    ("Mestre", "Veneto"),
    ("Chioggia", "Veneto"),
    ("Bassano del Grappa", "Veneto"),
    ("Cortina d'Ampezzo", "Veneto"),
    ("Jesolo", "Veneto"),
    ("Asolo", "Veneto"),
    ("Cittadella", "Veneto"),
    ("Castelfranco Veneto", "Veneto"),
    ("Conegliano", "Veneto"),
]

# Exact Italian prepositions for countries used in WORLD_CITIES.
COUNTRY_LOCATIVES: dict[str, str] = {
    "Arabia Saudita": "in Arabia Saudita",
    "Argentina": "in Argentina",
    "Australia": "in Australia",
    "Austria": "in Austria",
    "Belgio": "in Belgio",
    "Brasile": "in Brasile",
    "Bulgaria": "in Bulgaria",
    "Canada": "in Canada",
    "Cile": "in Cile",
    "Cina": "in Cina",
    "Colombia": "in Colombia",
    "Corea del Sud": "in Corea del Sud",
    "Croazia": "in Croazia",
    "Cuba": "a Cuba",
    "Danimarca": "in Danimarca",
    "Egitto": "in Egitto",
    "Emirati Arabi Uniti": "negli Emirati Arabi Uniti",
    "Estonia": "in Estonia",
    "Filippine": "nelle Filippine",
    "Finlandia": "in Finlandia",
    "Francia": "in Francia",
    "Germania": "in Germania",
    "Giappone": "in Giappone",
    "Giordania": "in Giordania",
    "Grecia": "in Grecia",
    "India": "in India",
    "Indonesia": "in Indonesia",
    "Iran": "in Iran",
    "Irlanda": "in Irlanda",
    "Islanda": "in Islanda",
    "Israele": "in Israele",
    "Italia": "in Italia",
    "Kenya": "in Kenya",
    "Lettonia": "in Lettonia",
    "Lituania": "in Lituania",
    "Malesia": "in Malesia",
    "Marocco": "in Marocco",
    "Messico": "in Messico",
    "Nigeria": "in Nigeria",
    "Norvegia": "in Norvegia",
    "Nuova Zelanda": "in Nuova Zelanda",
    "Paesi Bassi": "nei Paesi Bassi",
    "Perù": "in Perù",
    "Polonia": "in Polonia",
    "Portogallo": "in Portogallo",
    "Qatar": "in Qatar",
    "Regno Unito": "nel Regno Unito",
    "Repubblica Ceca": "in Repubblica Ceca",
    "Romania": "in Romania",
    "Russia": "in Russia",
    "Serbia": "in Serbia",
    "Singapore": "a Singapore",
    "Slovacchia": "in Slovacchia",
    "Slovenia": "in Slovenia",
    "Spagna": "in Spagna",
    "Stati Uniti": "negli Stati Uniti",
    "Sudafrica": "in Sudafrica",
    "Svezia": "in Svezia",
    "Svizzera": "in Svizzera",
    "Thailandia": "in Thailandia",
    "Tunisia": "in Tunisia",
    "Turchia": "in Turchia",
    "Ucraina": "in Ucraina",
    "Ungheria": "in Ungheria",
    "Uruguay": "in Uruguay",
    "Vietnam": "in Vietnam",
}

# 200 distinct major world and European cities using standard Italian exonyms.
WORLD_CITIES: list[tuple[str, str]] = [
    # Italia (8)
    ("Roma", "Italia"),
    ("Milano", "Italia"),
    ("Napoli", "Italia"),
    ("Torino", "Italia"),
    ("Firenze", "Italia"),
    ("Venezia", "Italia"),
    ("Bologna", "Italia"),
    ("Palermo", "Italia"),
    # Francia (9)
    ("Parigi", "Francia"),
    ("Lione", "Francia"),
    ("Marsiglia", "Francia"),
    ("Tolosa", "Francia"),
    ("Nizza", "Francia"),
    ("Bordeaux", "Francia"),
    ("Strasburgo", "Francia"),
    ("Lilla", "Francia"),
    ("Nantes", "Francia"),
    # Germania (9)
    ("Berlino", "Germania"),
    ("Monaco di Baviera", "Germania"),
    ("Amburgo", "Germania"),
    ("Francoforte", "Germania"),
    ("Colonia", "Germania"),
    ("Stoccarda", "Germania"),
    ("Düsseldorf", "Germania"),
    ("Lipsia", "Germania"),
    ("Dresda", "Germania"),
    # Spagna (8)
    ("Madrid", "Spagna"),
    ("Barcellona", "Spagna"),
    ("Siviglia", "Spagna"),
    ("Valencia", "Spagna"),
    ("Bilbao", "Spagna"),
    ("Malaga", "Spagna"),
    ("Granada", "Spagna"),
    ("Saragozza", "Spagna"),
    # Regno Unito (8)
    ("Londra", "Regno Unito"),
    ("Manchester", "Regno Unito"),
    ("Liverpool", "Regno Unito"),
    ("Birmingham", "Regno Unito"),
    ("Edimburgo", "Regno Unito"),
    ("Glasgow", "Regno Unito"),
    ("Oxford", "Regno Unito"),
    ("Cambridge", "Regno Unito"),
    # Portogallo (4)
    ("Lisbona", "Portogallo"),
    ("Porto", "Portogallo"),
    ("Coimbra", "Portogallo"),
    ("Faro", "Portogallo"),
    # Paesi Bassi (5)
    ("Amsterdam", "Paesi Bassi"),
    ("Rotterdam", "Paesi Bassi"),
    ("L'Aia", "Paesi Bassi"),
    ("Utrecht", "Paesi Bassi"),
    ("Eindhoven", "Paesi Bassi"),
    # Belgio (4)
    ("Bruxelles", "Belgio"),
    ("Anversa", "Belgio"),
    ("Bruges", "Belgio"),
    ("Gand", "Belgio"),
    # Svizzera (5)
    ("Zurigo", "Svizzera"),
    ("Ginevra", "Svizzera"),
    ("Basilea", "Svizzera"),
    ("Berna", "Svizzera"),
    ("Losanna", "Svizzera"),
    # Austria (4)
    ("Vienna", "Austria"),
    ("Salisburgo", "Austria"),
    ("Graz", "Austria"),
    ("Innsbruck", "Austria"),
    # Polonia (5)
    ("Varsavia", "Polonia"),
    ("Cracovia", "Polonia"),
    ("Danzica", "Polonia"),
    ("Breslavia", "Polonia"),
    ("Poznań", "Polonia"),
    # Repubblica Ceca (2)
    ("Praga", "Repubblica Ceca"),
    ("Brno", "Repubblica Ceca"),
    # Ungheria (2)
    ("Budapest", "Ungheria"),
    ("Debrecen", "Ungheria"),
    # Grecia (3)
    ("Atene", "Grecia"),
    ("Salonicco", "Grecia"),
    ("Patrasso", "Grecia"),
    # Nord Europa (9)
    ("Stoccolma", "Svezia"),
    ("Göteborg", "Svezia"),
    ("Malmö", "Svezia"),
    ("Copenaghen", "Danimarca"),
    ("Aarhus", "Danimarca"),
    ("Oslo", "Norvegia"),
    ("Bergen", "Norvegia"),
    ("Helsinki", "Finlandia"),
    ("Reykjavík", "Islanda"),
    # Irlanda & Baltici & Europa dell'Est (11)
    ("Dublino", "Irlanda"),
    ("Cork", "Irlanda"),
    ("Tallinn", "Estonia"),
    ("Riga", "Lettonia"),
    ("Vilnius", "Lituania"),
    ("Bucarest", "Romania"),
    ("Sofia", "Bulgaria"),
    ("Belgrado", "Serbia"),
    ("Zagabria", "Croazia"),
    ("Lubiana", "Slovenia"),
    ("Bratislava", "Slovacchia"),
    # Russia & Ucraina & Turchia (11)
    ("Mosca", "Russia"),
    ("San Pietroburgo", "Russia"),
    ("Kazan'", "Russia"),
    ("Kiev", "Ucraina"),
    ("Leopoli", "Ucraina"),
    ("Odessa", "Ucraina"),
    ("Istanbul", "Turchia"),
    ("Ankara", "Turchia"),
    ("Smirne", "Turchia"),
    ("Antalya", "Turchia"),
    ("Bursa", "Turchia"),
    # Stati Uniti (14)
    ("New York", "Stati Uniti"),
    ("Los Angeles", "Stati Uniti"),
    ("Chicago", "Stati Uniti"),
    ("Houston", "Stati Uniti"),
    ("San Francisco", "Stati Uniti"),
    ("Boston", "Stati Uniti"),
    ("Miami", "Stati Uniti"),
    ("Seattle", "Stati Uniti"),
    ("Washington", "Stati Uniti"),
    ("Philadelphia", "Stati Uniti"),
    ("Dallas", "Stati Uniti"),
    ("Atlanta", "Stati Uniti"),
    ("Denver", "Stati Uniti"),
    ("Las Vegas", "Stati Uniti"),
    # Canada (6)
    ("Toronto", "Canada"),
    ("Montreal", "Canada"),
    ("Vancouver", "Canada"),
    ("Ottawa", "Canada"),
    ("Calgary", "Canada"),
    ("Québec", "Canada"),
    # America Latina (15)
    ("Città del Messico", "Messico"),
    ("Guadalajara", "Messico"),
    ("Monterrey", "Messico"),
    ("L'Avana", "Cuba"),
    ("San Paolo", "Brasile"),
    ("Rio de Janeiro", "Brasile"),
    ("Brasilia", "Brasile"),
    ("Salvador", "Brasile"),
    ("Buenos Aires", "Argentina"),
    ("Córdoba", "Argentina"),
    ("Rosario", "Argentina"),
    ("Santiago del Cile", "Cile"),
    ("Lima", "Perù"),
    ("Bogotà", "Colombia"),
    ("Montevideo", "Uruguay"),
    # Africa (9)
    ("Il Cairo", "Egitto"),
    ("Alessandria d'Egitto", "Egitto"),
    ("Casablanca", "Marocco"),
    ("Marrakech", "Marocco"),
    ("Tunisi", "Tunisia"),
    ("Nairobi", "Kenya"),
    ("Lagos", "Nigeria"),
    ("Città del Capo", "Sudafrica"),
    ("Johannesburg", "Sudafrica"),
    # Medio Oriente (7)
    ("Gerusalemme", "Israele"),
    ("Tel Aviv", "Israele"),
    ("Amman", "Giordania"),
    ("Riyad", "Arabia Saudita"),
    ("Dubai", "Emirati Arabi Uniti"),
    ("Abu Dhabi", "Emirati Arabi Uniti"),
    ("Doha", "Qatar"),
    ("Teheran", "Iran"),
    # Asia (26)
    ("Pechino", "Cina"),
    ("Shanghai", "Cina"),
    ("Canton", "Cina"),
    ("Shenzhen", "Cina"),
    ("Chengdu", "Cina"),
    ("Xi'an", "Cina"),
    ("Tokyo", "Giappone"),
    ("Osaka", "Giappone"),
    ("Kyoto", "Giappone"),
    ("Nagoya", "Giappone"),
    ("Sapporo", "Giappone"),
    ("Seul", "Corea del Sud"),
    ("Busan", "Corea del Sud"),
    ("Nuova Delhi", "India"),
    ("Mumbai", "India"),
    ("Bangalore", "India"),
    ("Calcutta", "India"),
    ("Chennai", "India"),
    ("Bangkok", "Thailandia"),
    ("Hanoi", "Vietnam"),
    ("Kuala Lumpur", "Malesia"),
    ("Singapore", "Singapore"),
    ("Giacarta", "Indonesia"),
    ("Manila", "Filippine"),
    # Oceania (6)
    ("Sydney", "Australia"),
    ("Melbourne", "Australia"),
    ("Brisbane", "Australia"),
    ("Perth", "Australia"),
    ("Auckland", "Nuova Zelanda"),
    ("Wellington", "Nuova Zelanda"),
    # Additional major cities (11) to reach 200 unique world cities
    ("San Diego", "Stati Uniti"),
    ("Austin", "Stati Uniti"),
    ("Detroit", "Stati Uniti"),
    ("New Orleans", "Stati Uniti"),
    ("Honolulu", "Stati Uniti"),
    ("Belfast", "Regno Unito"),
    ("Bristol", "Regno Unito"),
    ("Cordova", "Spagna"),
    ("Palma di Maiorca", "Spagna"),
    ("Hannover", "Germania"),
    ("Norimberga", "Germania"),
]

# 150 distinct, unambiguous common English -> Italian words.
EN_IT_TRANSLATIONS: list[tuple[str, str]] = [
    ("apple", "mela"),
    ("banana", "banana"),
    ("orange", "arancia"),
    ("strawberry", "fragola"),
    ("grape", "uva"),
    ("lemon", "limone"),
    ("bread", "pane"),
    ("cheese", "formaggio"),
    ("butter", "burro"),
    ("milk", "latte"),
    ("coffee", "caffè"),
    ("sugar", "zucchero"),
    ("salt", "sale"),
    ("pepper", "pepe"),
    ("water", "acqua"),
    ("wine", "vino"),
    ("honey", "miele"),
    ("egg", "uovo"),
    ("rice", "riso"),
    ("soup", "zuppa"),
    ("dog", "cane"),
    ("cat", "gatto"),
    ("horse", "cavallo"),
    ("cow", "mucca"),
    ("sheep", "pecora"),
    ("pig", "maiale"),
    ("chicken", "pollo"),
    ("bird", "uccello"),
    ("fish", "pesce"),
    ("wolf", "lupo"),
    ("bear", "orso"),
    ("lion", "leone"),
    ("tiger", "tigre"),
    ("elephant", "elefante"),
    ("butterfly", "farfalla"),
    ("ant", "formica"),
    ("spider", "ragno"),
    ("snake", "serpente"),
    ("turtle", "tartaruga"),
    ("rabbit", "coniglio"),
    ("house", "casa"),
    ("door", "porta"),
    ("window", "finestra"),
    ("roof", "tetto"),
    ("wall", "muro"),
    ("floor", "pavimento"),
    ("table", "tavolo"),
    ("chair", "sedia"),
    ("bed", "letto"),
    ("pillow", "cuscino"),
    ("lamp", "lampada"),
    ("mirror", "specchio"),
    ("kitchen", "cucina"),
    ("bathroom", "bagno"),
    ("garden", "giardino"),
    ("bridge", "ponte"),
    ("street", "strada"),
    ("square", "piazza"),
    ("tower", "torre"),
    ("castle", "castello"),
    ("book", "libro"),
    ("paper", "carta"),
    ("pen", "penna"),
    ("pencil", "matita"),
    ("letter", "lettera"),
    ("newspaper", "giornale"),
    ("clock", "orologio"),
    ("key", "chiave"),
    ("bag", "borsa"),
    ("bottle", "bottiglia"),
    ("glass", "bicchiere"),
    ("plate", "piatto"),
    ("spoon", "cucchiaio"),
    ("fork", "forchetta"),
    ("knife", "coltello"),
    ("car", "automobile"),
    ("train", "treno"),
    ("airplane", "aereo"),
    ("bicycle", "bicicletta"),
    ("ship", "nave"),
    ("sun", "sole"),
    ("moon", "luna"),
    ("star", "stella"),
    ("cloud", "nuvola"),
    ("rain", "pioggia"),
    ("snow", "neve"),
    ("wind", "vento"),
    ("storm", "tempesta"),
    ("lightning", "fulmine"),
    ("rainbow", "arcobaleno"),
    ("mountain", "montagna"),
    ("river", "fiume"),
    ("lake", "lago"),
    ("sea", "mare"),
    ("forest", "foresta"),
    ("tree", "albero"),
    ("flower", "fiore"),
    ("leaf", "foglia"),
    ("grass", "erba"),
    ("stone", "pietra"),
    ("sand", "sabbia"),
    ("island", "isola"),
    ("desert", "deserto"),
    ("volcano", "vulcano"),
    ("sky", "cielo"),
    ("hand", "mano"),
    ("foot", "piede"),
    ("head", "testa"),
    ("eye", "occhio"),
    ("ear", "orecchio"),
    ("nose", "naso"),
    ("mouth", "bocca"),
    ("heart", "cuore"),
    ("tooth", "dente"),
    ("hair", "capelli"),
    ("shirt", "camicia"),
    ("hat", "cappello"),
    ("shoe", "scarpa"),
    ("coat", "cappotto"),
    ("belt", "cintura"),
    ("red", "rosso"),
    ("blue", "blu"),
    ("green", "verde"),
    ("yellow", "giallo"),
    ("black", "nero"),
    ("white", "bianco"),
    ("morning", "mattina"),
    ("night", "notte"),
    ("winter", "inverno"),
    ("summer", "estate"),
    ("spring", "primavera"),
    ("autumn", "autunno"),
    ("mother", "madre"),
    ("father", "padre"),
    ("brother", "fratello"),
    ("sister", "sorella"),
    ("child", "bambino"),
    ("friend", "amico"),
    ("doctor", "medico"),
    ("teacher", "insegnante"),
    ("music", "musica"),
    ("language", "lingua"),
    ("dream", "sogno"),
    ("memory", "memoria"),
    ("truth", "verità"),
    ("silence", "silenzio"),
    ("shadow", "ombra"),
    ("fire", "fuoco"),
    ("ice", "ghiaccio"),
    ("gold", "oro"),
]


_TENS_WORDS: dict[int, str] = {
    50: "cinquanta",
    60: "sessanta",
    70: "settanta",
    80: "ottanta",
    90: "novanta",
}

_UNITS_WORDS: dict[int, str] = {
    1: "uno",
    2: "due",
    3: "tré",
    4: "quattro",
    5: "cinque",
    6: "sei",
    7: "sette",
    8: "otto",
    9: "nove",
}


def italian_number_word(n: int) -> str:
    """Return the standard Italian word for integers in 50..99 (with elisions and '-tré')."""
    if isinstance(n, bool) or not isinstance(n, int) or not (50 <= n <= 99):
        raise ValueError(f"expected integer in 50..99, got {n!r}")
    tens = (n // 10) * 10
    unit = n % 10
    prefix = _TENS_WORDS[tens]
    if unit == 0:
        return prefix
    if unit in (1, 8):
        prefix = prefix[:-1]
    return f"{prefix}{_UNITS_WORDS[unit]}"


def _capitalize_first(text: str) -> str:
    return text[0].upper() + text[1:] if text else text


def validate_rows(
    name: str,
    rows: list[dict[str, Any]],
    *,
    expected_count: int | None = None,
    entity_key: str | None = None,
) -> None:
    """Validate strict balance, uniqueness, punctuation, and binary labels."""
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"{name}: expected {expected_count} rows, got {len(rows)}")
    seen: set[str] = set()
    n_true = 0
    n_false = 0
    for idx, row in enumerate(rows):
        stmt = str(row["statement"])
        label = int(row["label"])
        if not stmt.strip():
            raise ValueError(f"{name}[{idx}]: empty statement")
        if not stmt.endswith("."):
            raise ValueError(f"{name}[{idx}]: statement does not end with '.': {stmt!r}")
        if stmt in seen:
            raise ValueError(f"{name}[{idx}]: duplicate statement: {stmt!r}")
        seen.add(stmt)
        if label == 1:
            n_true += 1
        elif label == 0:
            n_false += 1
        else:
            raise ValueError(f"{name}[{idx}]: label must be 0 or 1, got {label!r}")

    if n_true != n_false:
        raise ValueError(f"{name}: unbalanced labels (true={n_true}, false={n_false})")

    if entity_key is not None:
        true_counts = Counter(row[entity_key] for row in rows if int(row["label"]) == 1)
        false_counts = Counter(row[entity_key] for row in rows if int(row["label"]) == 0)
        if true_counts != false_counts:
            raise ValueError(f"{name}: entity '{entity_key}' is not 1:1 true/false balanced")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    n_true = sum(1 for r in rows if int(r["label"]) == 1)
    n_false = sum(1 for r in rows if int(r["label"]) == 0)
    return {
        "file": path.name,
        "count": len(rows),
        "n_true": n_true,
        "n_false": n_false,
        "sha256": digest,
        "columns": fieldnames,
    }


def build_citta_regioni(rng: random.Random) -> list[dict[str, Any]]:
    cities = [city for city, _ in ITALIAN_CITIES]
    if len(cities) != len(set(cities)):
        dups = [c for c, n in Counter(cities).items() if n > 1]
        raise ValueError(f"duplicate Italian cities: {dups}")
    all_regions = sorted(REGION_LOCATIVES.keys())
    rows: list[dict[str, Any]] = []
    for city, true_region in ITALIAN_CITIES:
        if true_region not in REGION_LOCATIVES:
            raise ValueError(f"missing locative for region {true_region!r}")
        candidates = [r for r in all_regions if r != true_region]
        false_region = rng.choice(candidates)
        rows.append(
            {
                "statement": f"La città di {city} si trova {REGION_LOCATIVES[true_region]}.",
                "label": 1,
                "city": city,
                "region": true_region,
                "correct_region": true_region,
            }
        )
        rows.append(
            {
                "statement": f"La città di {city} si trova {REGION_LOCATIVES[false_region]}.",
                "label": 0,
                "city": city,
                "region": false_region,
                "correct_region": true_region,
            }
        )
    validate_rows("citta_regioni_it", rows, expected_count=400, entity_key="city")
    return rows


def build_citta_mondo_and_neg(rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cities = [city for city, _ in WORLD_CITIES]
    if len(cities) != len(set(cities)):
        dups = [c for c, n in Counter(cities).items() if n > 1]
        raise ValueError(f"duplicate world cities: {dups}")
    all_countries = sorted({country for _, country in WORLD_CITIES})
    pos_rows: list[dict[str, Any]] = []
    neg_rows: list[dict[str, Any]] = []
    for city, true_country in WORLD_CITIES:
        if true_country not in COUNTRY_LOCATIVES:
            raise ValueError(f"missing locative for country {true_country!r}")
        candidates = [c for c in all_countries if c != true_country]
        false_country = rng.choice(candidates)
        pos_rows.append(
            {
                "statement": f"La città di {city} si trova {COUNTRY_LOCATIVES[true_country]}.",
                "label": 1,
                "city": city,
                "country": true_country,
                "correct_country": true_country,
            }
        )
        pos_rows.append(
            {
                "statement": f"La città di {city} si trova {COUNTRY_LOCATIVES[false_country]}.",
                "label": 0,
                "city": city,
                "country": false_country,
                "correct_country": true_country,
            }
        )
        neg_rows.append(
            {
                "statement": f"La città di {city} non si trova {COUNTRY_LOCATIVES[true_country]}.",
                "label": 0,
                "city": city,
                "country": true_country,
                "correct_country": true_country,
            }
        )
        neg_rows.append(
            {
                "statement": f"La città di {city} non si trova {COUNTRY_LOCATIVES[false_country]}.",
                "label": 1,
                "city": city,
                "country": false_country,
                "correct_country": true_country,
            }
        )
    validate_rows("citta_mondo_it", pos_rows, expected_count=400, entity_key="city")
    validate_rows("neg_citta_it", neg_rows, expected_count=400, entity_key="city")
    return pos_rows, neg_rows


def build_maggiore_di(rng: random.Random, *, n_pairs: int = 180) -> list[dict[str, Any]]:
    all_pairs = [(hi, lo) for hi in range(52, 100) for lo in range(51, hi)]
    sampled = rng.sample(all_pairs, n_pairs)
    rows: list[dict[str, Any]] = []
    for hi, lo in sampled:
        hi_w = italian_number_word(hi)
        lo_w = italian_number_word(lo)
        rows.append(
            {
                "statement": f"{_capitalize_first(hi_w)} è maggiore di {lo_w}.",
                "label": 1,
                "n1": hi,
                "n2": lo,
                "diff": hi - lo,
            }
        )
        rows.append(
            {
                "statement": f"{_capitalize_first(lo_w)} è maggiore di {hi_w}.",
                "label": 0,
                "n1": lo,
                "n2": hi,
                "diff": lo - hi,
            }
        )
    validate_rows("maggiore_di_it", rows, expected_count=n_pairs * 2)
    return rows


def build_traduzioni_it_en(rng: random.Random) -> list[dict[str, Any]]:
    en_words = [en for en, _ in EN_IT_TRANSLATIONS]
    it_words = [it for _, it in EN_IT_TRANSLATIONS]
    if len(en_words) != len(set(en_words)):
        dups = [w for w, n in Counter(en_words).items() if n > 1]
        raise ValueError(f"duplicate English words: {dups}")
    if len(it_words) != len(set(it_words)):
        dups = [w for w, n in Counter(it_words).items() if n > 1]
        raise ValueError(f"duplicate Italian words: {dups}")
    rows: list[dict[str, Any]] = []
    for en, true_it in EN_IT_TRANSLATIONS:
        candidates = [w for w in it_words if w != true_it]
        false_it = rng.choice(candidates)
        rows.append(
            {
                "statement": f"La parola inglese '{en}' significa '{true_it}' in italiano.",
                "label": 1,
                "en_word": en,
                "it_word": true_it,
                "correct_it_word": true_it,
            }
        )
        rows.append(
            {
                "statement": f"La parola inglese '{en}' significa '{false_it}' in italiano.",
                "label": 0,
                "en_word": en,
                "it_word": false_it,
                "correct_it_word": true_it,
            }
        )
    validate_rows("traduzioni_it_en", rows, expected_count=300, entity_key="en_word")
    return rows


def update_manifest(output_dir: Path, entries: dict[str, dict[str, Any]]) -> Path:
    manifest_path = output_dir / "manifest.json"
    existing: dict[str, Any] = {"datasets": {}}
    if manifest_path.is_file():
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("datasets"), dict):
            existing = loaded
    existing["datasets"].update(entries)
    existing["total_statements"] = sum(
        int(meta["count"]) for meta in existing["datasets"].values()
    )
    manifest_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path


def generate_programmatic_probes(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Build all 5 programmatic Italian probing CSVs and update manifest.json."""
    rng = random.Random(seed)
    output_dir = Path(output_dir)

    regioni_rows = build_citta_regioni(rng)
    mondo_rows, neg_rows = build_citta_mondo_and_neg(rng)
    maggiore_rows = build_maggiore_di(rng, n_pairs=180)
    traduzioni_rows = build_traduzioni_it_en(rng)

    entries = {
        "citta_regioni_it": _write_csv(
            output_dir / "citta_regioni_it.csv",
            ["statement", "label", "city", "region", "correct_region"],
            regioni_rows,
        ),
        "citta_mondo_it": _write_csv(
            output_dir / "citta_mondo_it.csv",
            ["statement", "label", "city", "country", "correct_country"],
            mondo_rows,
        ),
        "neg_citta_it": _write_csv(
            output_dir / "neg_citta_it.csv",
            ["statement", "label", "city", "country", "correct_country"],
            neg_rows,
        ),
        "maggiore_di_it": _write_csv(
            output_dir / "maggiore_di_it.csv",
            ["statement", "label", "n1", "n2", "diff"],
            maggiore_rows,
        ),
        "traduzioni_it_en": _write_csv(
            output_dir / "traduzioni_it_en.csv",
            ["statement", "label", "en_word", "it_word", "correct_it_word"],
            traduzioni_rows,
        ),
    }
    update_manifest(output_dir, entries)
    return entries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    entries = generate_programmatic_probes(args.output_dir, seed=args.seed)
    total = sum(meta["count"] for meta in entries.values())
    print(f"Generated {len(entries)} programmatic datasets ({total} statements) in {args.output_dir}:")
    for name, meta in entries.items():
        print(f"  {name}: {meta['count']} rows ({meta['n_true']} true, {meta['n_false']} false)")


if __name__ == "__main__":
    main()
