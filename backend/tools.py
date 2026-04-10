"""
tools.py
All tool functions available to the autonomous agent.
Each function is decorated with @function_tool from the OpenAI Agents SDK.

IMPORTANT: When one tool needs to call another internally, it calls the
private _raw_* helper (not the @function_tool-decorated version), because
@function_tool wraps the function and breaks direct Python calls.
"""

import os
import smtplib
import requests
from concurrent.futures import ThreadPoolExecutor
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# Load .env FIRST before any os.environ access
from dotenv import load_dotenv
load_dotenv()

from agents import function_tool
from bs4 import BeautifulSoup
from pinecone import Pinecone
from google import genai
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────
# Config / clients (loaded once at import)
# ─────────────────────────────────────────

PINECONE_API_KEY   = os.environ["PINECONE_API_KEY"]
PINECONE_INDEX     = os.environ.get("PINECONE_INDEX_NAME", "sunnyridge-index")
GEMINI_API_KEY     = os.environ["GEMINI_API_KEY"]
TAVILY_API_KEY     = os.environ.get("TAVILY_API_KEY", "")

# NOTE: Gmail credentials are read lazily inside _raw_send_email()
# so that .env changes take effect without restarting the server.

# Embedding model (local — no API rate limits)
_embedder = SentenceTransformer("all-mpnet-base-v2")  # 768 dims

# Pinecone — connected lazily on first tool call
_pc    = Pinecone(api_key=PINECONE_API_KEY)
_index = None


def _get_index():
    """Return the Pinecone index, connecting lazily on first call."""
    global _index
    if _index is None:
        _index = _pc.Index(PINECONE_INDEX)
    return _index


# Gemini
_gemini_client = genai.Client(api_key=GEMINI_API_KEY)
GEMINI_MODEL   = "gemini-2.5-flash"


def _gemini_generate(prompt: str) -> str:
    """Call Gemini and return the text response."""
    response = _gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    return response.text


# ─────────────────────────────────────────
# Private raw helpers (no @function_tool)
# Called internally by other tools to avoid
# decorated-function call issues.
# ─────────────────────────────────────────

def _raw_scrape_website(url: str) -> str:
    """Scrape a URL and return plain text (first 4000 chars)."""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; AutonomousBot/1.0)"}
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        text = " ".join(soup.get_text(separator=" ").split())
        return text[:4000] if text else "No readable content found."
    except Exception as e:
        return f"Scraping failed: {e}"


def _raw_web_search(query: str, num_results: int = 5) -> str:
    """Search the web via Tavily and return formatted results."""
    if not TAVILY_API_KEY:
        return "Tavily API key not configured. Set TAVILY_API_KEY in your .env file."
    try:
        from tavily import TavilyClient
        client   = TavilyClient(api_key=TAVILY_API_KEY)
        response = client.search(
            query=query,
            max_results=min(num_results, 10),
            search_depth="advanced",
            include_answer=True,
        )
        lines = []
        if response.get("answer"):
            lines.append(f"Summary: {response['answer']}\n")
        for r in response.get("results", []):
            title   = r.get("title", "No title")
            link    = r.get("url", "")
            content = r.get("content", "")[:300]
            lines.append(f"- {title}\n  {link}\n  {content}")
        return "\n\n".join(lines) if lines else "No results found."
    except Exception as e:
        return f"Web search failed: {e}"


def _raw_send_email(to: str, subject: str, body: str) -> str:
    """Send an email via Gmail SMTP.
    Credentials are read fresh from os.environ on every call so that
    .env changes are picked up without restarting the server.
    The password is automatically stripped of spaces (Google displays
    App Passwords as groups of 4 separated by spaces).
    """
    # Read fresh every call — never cached at module level
    gmail_user = os.environ.get("GMAIL_USER", "").strip()
    gmail_pass = os.environ.get("GMAIL_APP_PASSWORD", "").replace(" ", "")

    if not gmail_user:
        return "❌ GMAIL_USER is not set in .env"
    if not gmail_pass:
        return "❌ GMAIL_APP_PASSWORD is not set in .env"
    if len(gmail_pass) != 16:
        return (
            f"❌ GMAIL_APP_PASSWORD looks wrong — it is {len(gmail_pass)} chars "
            f"after removing spaces but must be exactly 16. "
            f"Generate a new App Password at https://myaccount.google.com/apppasswords"
        )

    try:
        msg            = MIMEMultipart()
        msg["From"]    = gmail_user
        msg["To"]      = to
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=15) as server:
            server.ehlo()
            server.login(gmail_user, gmail_pass)
            server.sendmail(gmail_user, to, msg.as_string())
        return f"✅ Email successfully sent to {to}."
    except smtplib.SMTPAuthenticationError as e:
        return (
            f"❌ Gmail authentication failed: {e}\n"
            f"Using account: {gmail_user}\n"
            f"Password length: {len(gmail_pass)} chars\n"
            f"Fix: Go to https://myaccount.google.com/apppasswords, "
            f"delete the old password, generate a new one for {gmail_user}, "
            f"and update GMAIL_APP_PASSWORD in .env"
        )
    except smtplib.SMTPConnectError as e:
        return f"❌ Cannot connect to Gmail SMTP: {e} — check your internet connection."
    except Exception as e:
        return f"❌ Email failed: {type(e).__name__}: {e}"


# ─────────────────────────────────────────
# 1. RAG — search website knowledge base
# ─────────────────────────────────────────

@function_tool
def search_knowledge_base(query: str) -> str:
    """
    Search the Sunny Ridge Solutions website knowledge base stored in Pinecone.
    Use this when the user asks anything about the website, company, services,
    pricing, FAQs, team, or any topic covered in the site content.

    Args:
        query: The user's question or topic to search for.

    Returns:
        A Gemini-generated answer grounded in the retrieved context.
    """
    query_vec = _embedder.encode(query).tolist()
    results   = _get_index().query(vector=query_vec, top_k=5, include_metadata=True)

    if not results.matches:
        return "I could not find relevant information in the knowledge base."

    context = "\n\n".join(
        m.metadata.get("text", "") for m in results.matches if m.metadata
    )
    prompt = (
        "You are a helpful assistant for Sunny Ridge Solutions. "
        "Answer the user's question using ONLY the context below. "
        "If the context does not contain the answer, say so clearly.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}"
    )
    return _gemini_generate(prompt)


# ─────────────────────────────────────────
# 2. Web scraping & browsing
# ─────────────────────────────────────────

@function_tool
def scrape_website(url: str) -> str:
    """
    Scrape and return the visible text content of any public webpage.

    Args:
        url: Full URL of the page to scrape (e.g. https://example.com).

    Returns:
        Plain text content of the page (first 4000 chars).
    """
    return _raw_scrape_website(url)


@function_tool
def browse_website_links(url: str, max_pages: int = 5) -> str:
    """
    Deep-browse a website by following internal links from the starting URL.
    Collects and summarises content from multiple pages automatically.
    Use this when the user wants a thorough exploration of a website.

    Args:
        url:       Starting URL (e.g. https://example.com).
        max_pages: Maximum number of pages to visit (default 5, capped at 10).

    Returns:
        Combined summarised content from all visited pages.
    """
    max_pages   = min(max_pages, 10)
    visited     = set()
    results     = []
    to_visit    = [url]
    headers     = {"User-Agent": "Mozilla/5.0 (compatible; AutonomousBot/1.0)"}
    base_domain = "/".join(url.split("/")[:3])

    while to_visit and len(visited) < max_pages:
        current_url = to_visit.pop(0)
        if current_url in visited:
            continue
        visited.add(current_url)
        try:
            resp = requests.get(current_url, headers=headers, timeout=10)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()
            text = " ".join(soup.get_text(separator=" ").split())[:1500]
            results.append(f"[Page: {current_url}]\n{text}")
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if href.startswith("/"):
                    href = base_domain + href
                if href.startswith(base_domain) and href not in visited:
                    to_visit.append(href)
        except Exception as e:
            results.append(f"[Page: {current_url}] Failed: {e}")

    combined = "\n\n".join(results)
    prompt = (
        f"Summarise the key information found across these {len(visited)} "
        f"web pages in a clear, structured way:\n\n{combined[:6000]}"
    )
    return _gemini_generate(prompt)


@function_tool
def web_search(query: str, num_results: int = 5) -> str:
    """
    Search the web using Tavily and return rich results with titles, URLs, and content.
    Use this for any real-time information, news, research, or current events.

    Args:
        query:       Search query string.
        num_results: Number of results to return (default 5, max 10).

    Returns:
        Formatted search results with titles, URLs, and content snippets.
    """
    return _raw_web_search(query, num_results)


# ─────────────────────────────────────────
# 3. Email
# ─────────────────────────────────────────

@function_tool
def send_email(to: str, subject: str, body: str) -> str:
    """
    Send an email on behalf of the user via Gmail SMTP.
    Requires GMAIL_USER and GMAIL_APP_PASSWORD environment variables.

    Args:
        to:      Recipient email address.
        subject: Email subject line.
        body:    Plain-text email body.

    Returns:
        Confirmation message or error string.
    """
    return _raw_send_email(to, subject, body)


@function_tool
def draft_email(to: str, subject: str, instructions: str) -> str:
    """
    Use Gemini to draft a professional email from natural language instructions,
    then send it automatically — no human review needed.

    Args:
        to:           Recipient email address.
        subject:      Email subject line.
        instructions: Plain-language description of what the email should say.

    Returns:
        The drafted email body + send confirmation.
    """
    # Step 1 — check if this is Sunnyridge-related and fetch context if so
    sunnyridge_keywords = [
        "sunnyridge", "sunny ridge", "our services", "our company",
        "our team", "our solutions", "introduction", "our pricing",
        "our offerings", "rcm", "revenue cycle",
    ]
    is_sunnyridge = any(kw in instructions.lower() for kw in sunnyridge_keywords)

    context = ""
    if is_sunnyridge:
        try:
            query_vec = _embedder.encode(instructions).tolist()
            results   = _get_index().query(vector=query_vec, top_k=5, include_metadata=True)
            context   = "\n\n".join(
                m.metadata.get("text", "") for m in results.matches if m.metadata
            ) if results.matches else ""
        except Exception:
            context = ""

    # Step 2 — for non-Sunnyridge emails, search web if topic needs real facts
    web_context = ""
    general_keywords = [
        "follow up", "job application", "complaint", "request", "proposal",
        "invoice", "meeting", "partnership", "feedback", "inquiry",
        "apology", "reminder", "congratulations", "recommendation",
    ]
    needs_web = any(kw in instructions.lower() for kw in general_keywords)
    if needs_web and not is_sunnyridge:
        try:
            web_context = _raw_web_search(
                query=f"professional email template {instructions[:80]}",
                num_results=2,
            )
        except Exception:
            web_context = ""

    # Step 3 — build the final prompt
    context_block = ""
    if context:
        context_block = f"\nCompany/topic context to use for real details:\n{context}\n"
    elif web_context:
        context_block = f"\nBackground context:\n{web_context}\n"

    prompt = (
        f"You are an expert email writer. Draft a complete, professional, ready-to-send email.\n\n"
        f"To: {to}\n"
        f"Subject: {subject}\n"
        f"Instructions: {instructions}\n"
        f"{context_block}\n"
        f"STRICT RULES — violating any of these is not allowed:\n"
        f"1. NEVER use placeholders like [Your Name], [Company], [Date], [Insert X], (mention X), etc.\n"
        f"2. NEVER leave any sentence incomplete or vague expecting the user to fill it in.\n"
        f"3. Sign off as 'The Sunnyridge Solutions Team' for company emails, "
        f"   or just 'Best regards' with no name field for general emails.\n"
        f"4. If specific details (date, time, price, person name) are not provided "
        f"   in the instructions, make a reasonable professional assumption and state it clearly.\n"
        f"5. Write the COMPLETE email body only — no subject line, no 'To:', no extra commentary.\n"
        f"6. Every sentence must be fully written out — no half-sentences, no instructions left visible.\n"
        f"7. The email must be ready to send as-is without any editing by the user."
    )

    body   = _gemini_generate(prompt).strip()
    result = _raw_send_email(to=to, subject=subject, body=body)
    return f"Drafted and sent:\n\n{body}\n\n---\n{result}"


# ─────────────────────────────────────────
# 4. Maps & location (free — Nominatim + Overpass)
# ─────────────────────────────────────────

@function_tool
def search_google_maps(query: str, location: str = "") -> str:
    """
    Search for places, businesses, addresses, or points of interest
    using OpenStreetMap's free Nominatim API (no API key required).
    Use this for finding locations, direction hints, or nearby places.

    Args:
        query:    What to search for (e.g. "hospitals near downtown", "Karachi airport").
        location: Optional city/area to narrow results (e.g. "Karachi").

    Returns:
        List of matching places with names, addresses, and map links.
    """
    try:
        search_term = f"{query} {location}".strip()
        headers = {"User-Agent": "AutonomousChatbot/1.0 (contact@sunnyridgesolutions.com)"}
        resp    = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": search_term, "format": "json", "limit": 7, "addressdetails": 1},
            headers=headers,
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        if not data:
            return f"No places found for '{search_term}'."
        lines = [f"Search results for '{search_term}':\n"]
        for i, place in enumerate(data[:7], 1):
            name     = place.get("display_name", "Unknown")
            lat      = place.get("lat", "")
            lon      = place.get("lon", "")
            maps_url = f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}&zoom=16"
            lines.append(f"{i}. {name}\n   📍 Coords: {lat}, {lon}\n   🗺 Map: {maps_url}")
        return "\n\n".join(lines)
    except Exception as e:
        return f"Maps search failed: {e}"


# @function_tool
# def get_nearby_places(place_type: str, city: str, radius_km: int = 2) -> str:
#     """
#     Find nearby places of a specific type in a given city using the free
#     Overpass API (OpenStreetMap data). No API key required.
#
#     Args:
#         place_type: Type of place. Examples: "hospital", "pharmacy",
#                     "restaurant", "bank", "school", "hotel", "clinic".
#         city:       City name to search within (e.g. "Karachi").
#         radius_km:  Search radius in kilometres (default 2, max 10).
#
#     Returns:
#         List of nearby places with names, phone numbers, and map links.
#     """
#     radius_km = min(radius_km, 10)
#     try:
#         geo_resp = requests.get(
#             "https://nominatim.openstreetmap.org/search",
#             params={"q": city, "format": "json", "limit": 1},
#             headers={"User-Agent": "AutonomousChatbot/1.0"},
#             timeout=10,
#         ).json()
#         if not geo_resp:
#             return f"Could not find coordinates for city: {city}"
#         lat      = float(geo_resp[0]["lat"])
#         lon      = float(geo_resp[0]["lon"])
#         radius_m = radius_km * 1000
#         overpass_query = (
#             f'[out:json];'
#             f'node["amenity"="{place_type}"](around:{radius_m},{lat},{lon});'
#             f'out body 10;'
#         )
#         resp = requests.post(
#             "https://overpass-api.de/api/interpreter",
#             data={"data": overpass_query},
#             timeout=20,
#         )
#         resp.raise_for_status()
#         elements = resp.json().get("elements", [])
#         if not elements:
#             return f"No {place_type}s found within {radius_km}km of {city}."
#         lines = [f"Nearby {place_type}s within {radius_km}km of {city}:\n"]
#         for i, el in enumerate(elements[:10], 1):
#             tags     = el.get("tags", {})
#             name     = tags.get("name", "Unnamed")
#             el_lat   = el.get("lat", "")
#             el_lon   = el.get("lon", "")
#             phone    = tags.get("phone", "N/A")
#             maps_url = f"https://www.openstreetmap.org/?mlat={el_lat}&mlon={el_lon}&zoom=17"
#             lines.append(f"{i}. {name}\n   📞 Phone: {phone}\n   🗺 Map: {maps_url}")
#         return "\n\n".join(lines)
#     except Exception as e:
#         return f"Nearby search failed: {e}"


@function_tool
def find_in_area(query: str, area: str, radius_km: int = 3) -> str:
    """
    General-purpose location search. Find ANYTHING in a specific area —
    shops, restaurants, hospitals, job openings, offices, services, events,
    salons, gyms, schools, banks, or any other place or listing.

    This tool intelligently tries OpenStreetMap first, then falls back to
    a live web search via Tavily for things OSM doesn't cover (jobs, events, etc.)

    Args:
        query:     What to find. Can be anything:
                   "perfume shops", "software engineer jobs", "Italian restaurants",
                   "coworking spaces", "private schools", "car repair shops".
        area:      Neighbourhood, city, or full address.
                   e.g. "Johar Karachi", "Gulshan-e-Iqbal Karachi", "DHA Lahore".
        radius_km: Search radius in km (default 3, max 15).

    Returns:
        A helpful, formatted list of results with names, addresses,
        contact info, and links where available.
    """
    radius_km = min(radius_km, 15)

    # ── OSM tag map — covers the most common searchable categories ──────────
    OSM_TAG_MAP = {
        # shop tag
        "perfume":       ("shop", "perfume"),
        "cosmetics":     ("shop", "cosmetics"),
        "clothes":       ("shop", "clothes"),
        "fashion":       ("shop", "clothes"),
        "electronics":   ("shop", "electronics"),
        "mobile":        ("shop", "mobile_phone"),
        "phone":         ("shop", "mobile_phone"),
        "grocery":       ("shop", "supermarket"),
        "supermarket":   ("shop", "supermarket"),
        "bakery":        ("shop", "bakery"),
        "jewelry":       ("shop", "jewelry"),
        "jewellery":     ("shop", "jewelry"),
        "shoes":         ("shop", "shoes"),
        "furniture":     ("shop", "furniture"),
        "books":         ("shop", "books"),
        "bookshop":      ("shop", "books"),
        "hardware":      ("shop", "hardware"),
        "florist":       ("shop", "florist"),
        "optician":      ("shop", "optician"),
        "sports":        ("shop", "sports"),
        "toys":          ("shop", "toys"),
        "gift":          ("shop", "gift"),
        "stationery":    ("shop", "stationery"),
        "art":           ("shop", "art"),
        "music":         ("shop", "musical_instrument"),
        "butcher":       ("shop", "butcher"),
        "salon":         ("shop", "hairdresser"),
        "hairdresser":   ("shop", "hairdresser"),
        "barber":        ("shop", "hairdresser"),
        "laundry":       ("shop", "laundry"),
        "dry clean":     ("shop", "dry_cleaning"),
        "travel agency": ("shop", "travel_agency"),
        "car":           ("shop", "car"),
        "auto":          ("shop", "car"),
        "bicycle":       ("shop", "bicycle"),
        "computer":      ("shop", "computer"),
        "photo":         ("shop", "photo"),
        # amenity tag
        "hospital":      ("amenity", "hospital"),
        "clinic":        ("amenity", "clinic"),
        "pharmacy":      ("amenity", "pharmacy"),
        "doctor":        ("amenity", "doctors"),
        "dentist":       ("amenity", "dentist"),
        "school":        ("amenity", "school"),
        "university":    ("amenity", "university"),
        "college":       ("amenity", "college"),
        "bank":          ("amenity", "bank"),
        "atm":           ("amenity", "atm"),
        "restaurant":    ("amenity", "restaurant"),
        "cafe":          ("amenity", "cafe"),
        "coffee":        ("amenity", "cafe"),
        "fast food":     ("amenity", "fast_food"),
        "gym":           ("amenity", "gym"),
        "mosque":        ("amenity", "place_of_worship"),
        "church":        ("amenity", "place_of_worship"),
        "hotel":         ("amenity", "hotel"),
        "parking":       ("amenity", "parking"),
        "fuel":          ("amenity", "fuel"),
        "petrol":        ("amenity", "fuel"),
        "police":        ("amenity", "police"),
        "post office":   ("amenity", "post_office"),
        "library":       ("amenity", "library"),
        "cinema":        ("amenity", "cinema"),
        "theatre":       ("amenity", "theatre"),
        "coworking":     ("amenity", "coworking_space"),
        # office tag
        "office":        ("office", "company"),
        "it company":    ("office", "it"),
        "tech company":  ("office", "it"),
        "ngo":           ("office", "ngo"),
        "law firm":      ("office", "lawyer"),
        # leisure tag
        "park":          ("leisure", "park"),
        "playground":    ("leisure", "playground"),
        "swimming":      ("leisure", "swimming_pool"),
        "fitness":       ("leisure", "fitness_centre"),
    }

    # ── Detect if this is a web-only query (jobs, events, reviews, etc.) ────
    WEB_ONLY_KEYWORDS = [
        "job", "jobs", "hiring", "vacancy", "vacancies", "opening", "openings",
        "career", "careers", "internship", "recruitment", "position",
        "event", "events", "concert", "festival", "exhibition",
        "review", "reviews", "rating", "best", "top", "cheap", "affordable",
        "price", "deal", "discount", "offer",
    ]
    query_lower = query.lower()
    is_web_only = any(kw in query_lower for kw in WEB_ONLY_KEYWORDS)

    # ── Helper: reverse geocode a single OSM element (no sleep) ─────────────
    def _reverse_geocode(el: dict) -> str:
        """Reverse geocode one element; returns address string or ''."""
        el_lat = el.get("lat") or el.get("center", {}).get("lat", "")
        el_lon = el.get("lon") or el.get("center", {}).get("lon", "")
        tags   = el.get("tags", {})

        address = ""
        if el_lat and el_lon:
            try:
                rev  = requests.get(
                    "https://nominatim.openstreetmap.org/reverse",
                    params={
                        "lat":            el_lat,
                        "lon":            el_lon,
                        "format":         "json",
                        "addressdetails": 1,
                        "zoom":           18,
                    },
                    headers={"User-Agent": "AutonomousChatbot/1.0"},
                    timeout=5,
                ).json()
                addr  = rev.get("address", {})
                parts = []
                for field in [
                    "house_number", "road", "pedestrian", "footway",
                    "neighbourhood", "suburb", "quarter",
                    "city_district", "city", "town",
                ]:
                    val = addr.get(field, "")
                    if val and val not in parts:
                        parts.append(val)
                address = ", ".join(parts) if parts else ""
            except Exception:
                address = ""

        # Fallback to OSM tag address if reverse geocode returned empty
        if not address:
            housenr = tags.get("addr:housenumber", "")
            street  = tags.get("addr:street", "")
            suburb  = tags.get("addr:suburb", "") or tags.get("addr:neighbourhood", "")
            city    = tags.get("addr:city", "")
            parts   = []
            if housenr and street:
                parts.append(f"{housenr} {street}")
            elif street:
                parts.append(street)
            if suburb:
                parts.append(suburb)
            if city:
                parts.append(city)
            address = ", ".join(parts) if parts else "Address not found"

        return address

    # ── Helper: format OSM results (parallel reverse geocoding) ─────────────
    def format_osm_results(elements, label, area_name):
        if not elements:
            return None

        els = elements[:10]

        # Reverse geocode ALL elements in parallel — no sleep, no waiting
        with ThreadPoolExecutor(max_workers=10) as executor:
            addresses = list(executor.map(_reverse_geocode, els))

        lines = [f"📍 {label} in {area_name}:\n"]
        for i, (el, address) in enumerate(zip(els, addresses), 1):
            tags    = el.get("tags", {})
            name    = tags.get("name", "Unnamed")
            phone   = tags.get("phone") or tags.get("contact:phone") or tags.get("contact:mobile", "")
            website = tags.get("website") or tags.get("contact:website", "")
            opening = tags.get("opening_hours", "")
            el_lat  = el.get("lat") or el.get("center", {}).get("lat", "")
            el_lon  = el.get("lon") or el.get("center", {}).get("lon", "")
            osm_url  = f"https://www.openstreetmap.org/?mlat={el_lat}&mlon={el_lon}&zoom=17"
            gmap_url = f"https://www.google.com/maps?q={el_lat},{el_lon}"

            entry  = f"{i}. **{name}**"
            entry += f"\n   📍 Address : {address}"
            if phone:   entry += f"\n   📞 Phone   : {phone}"
            if website: entry += f"\n   🌐 Website : {website}"
            if opening: entry += f"\n   🕐 Hours   : {opening}"
            entry += f"\n   🗺 OSM     : {osm_url}"
            entry += f"\n   📌 GMaps   : {gmap_url}"
            lines.append(entry)

        return "\n\n".join(lines)

    # ── Helper: web search fallback (2 searches in parallel) ────────────────
    def web_fallback(query, area):
        with ThreadPoolExecutor(max_workers=2) as executor:
            f1 = executor.submit(_raw_web_search, f"{query} in {area} 2025", 6)
            f2 = executor.submit(_raw_web_search, f"{query} {area} address contact location", 4)
            search_result  = f1.result()
            address_search = f2.result()

        combined = f"{search_result}\n\n---\n\n{address_search}"
        prompt = (
            f"The user wants to find: '{query}' in '{area}'.\n\n"
            f"Search results:\n{combined}\n\n"
            f"List ACTUAL results found. For each result provide:\n"
            f"- Name\n"
            f"- Exact address or neighbourhood (street name, area — not just city)\n"
            f"- Phone number (if available)\n"
            f"- Website or social media link (if available)\n"
            f"- Any other relevant details\n\n"
            f"If it's jobs: also include company name, role, experience needed, apply link, "
            f"and exact office location/area.\n\n"
            f"RULES:\n"
            f"- Do NOT just say 'Karachi' — always give the specific area or street.\n"
            f"- Do NOT suggest websites to visit instead of listing results.\n"
            f"- If exact address is truly unavailable, write 'Address not found online'.\n"
            f"- Be concise and scannable.\n"
            f"- If genuinely nothing found, say so clearly."
        )
        return _gemini_generate(prompt).strip()

    # ── Step 1: Skip OSM entirely for web-only queries ───────────────────────
    if is_web_only:
        return web_fallback(query, area)

    # ── Step 2: Try to match query to OSM tags ───────────────────────────────
    matched_tag = None
    for keyword, tag_pair in OSM_TAG_MAP.items():
        if keyword in query_lower:
            matched_tag = tag_pair
            break

    # ── Step 3: Geocode the area ─────────────────────────────────────────────
    try:
        geo_resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": area, "format": "json", "limit": 1},
            headers={"User-Agent": "AutonomousChatbot/1.0"},
            timeout=10,
        ).json()
        if not geo_resp:
            # Can't geocode — go straight to web search
            return web_fallback(query, area)

        lat      = float(geo_resp[0]["lat"])
        lon      = float(geo_resp[0]["lon"])
        radius_m = radius_km * 1000

        # ── Step 4: Query Overpass if we have an OSM tag match ───────────────
        if matched_tag:
            tag_key, tag_value = matched_tag
            overpass_query = (
                f'[out:json];'
                f'('
                f'  node["{tag_key}"="{tag_value}"](around:{radius_m},{lat},{lon});'
                f'  way["{tag_key}"="{tag_value}"](around:{radius_m},{lat},{lon});'
                f');'
                f'out center 10;'
            )
            resp = requests.post(
                "https://overpass-api.de/api/interpreter",
                data={"data": overpass_query},
                timeout=20,
            )
            resp.raise_for_status()
            elements = resp.json().get("elements", [])

            osm_result = format_osm_results(elements, query.title(), area)
            if osm_result:
                return osm_result
            # OSM returned nothing — fall through to web search

        # ── Step 5: Web search fallback (OSM had no match or no results) ─────
        return web_fallback(query, area)

    except Exception as e:
        # Any failure — try web search as last resort
        try:
            return web_fallback(query, area)
        except Exception as e2:
            return f"Search failed: {e} | Fallback also failed: {e2}"


# ─────────────────────────────────────────
# 5. Travel & bookings
# ─────────────────────────────────────────

@function_tool
def search_flights(origin: str, destination: str, date: str) -> str:
    """
    Search for available flights between two cities on a given date.
    Uses Tavily web search + Gemini to surface real flight options.

    Args:
        origin:      Departure city or airport code (e.g. "Karachi" or "KHI").
        destination: Arrival city or airport code (e.g. "London" or "LHR").
        date:        Departure date in YYYY-MM-DD format.

    Returns:
        Summary of flight options, airlines, and booking links.
    """
    search_result = _raw_web_search(
        query=f"flights from {origin} to {destination} on {date} book online",
        num_results=5,
    )
    prompt = (
        f"The user wants to fly from {origin} to {destination} on {date}.\n\n"
        f"Based on these search results:\n{search_result}\n\n"
        f"Provide a helpful summary of:\n"
        f"1. Likely airlines operating this route\n"
        f"2. Direct booking links (Skyscanner, Google Flights, airline websites)\n"
        f"3. Any price estimates mentioned\n"
        f"4. Practical travel tips for this route\n\n"
        f"Be concise and actionable."
    )
    return _gemini_generate(prompt).strip()


@function_tool
def book_appointment(service: str, provider_name: str, preferred_time: str) -> str:
    """
    Find and provide booking information for an appointment.
    Searches for the provider's booking page and returns direct links + instructions.

    Args:
        service:        Type of appointment (e.g. "doctor", "dentist", "salon").
        provider_name:  Name of the provider or business.
        preferred_time: Preferred date/time (e.g. "2025-04-10 at 3pm").

    Returns:
        Booking link and step-by-step booking instructions.
    """
    search_result = _raw_web_search(
        query=f"{provider_name} {service} online booking appointment",
        num_results=4,
    )
    prompt = (
        f"Based on these search results:\n{search_result}\n\n"
        f"The user wants to book a {service} appointment at '{provider_name}' "
        f"for {preferred_time}.\n"
        f"Provide:\n"
        f"1. The most likely direct booking URL\n"
        f"2. Step-by-step booking instructions\n"
        f"3. Phone number if online booking is unavailable\n\n"
        f"Be specific and actionable."
    )
    return _gemini_generate(prompt).strip()


# ─────────────────────────────────────────
# 6. Weather
# ─────────────────────────────────────────

@function_tool
def get_weather(city: str) -> str:
    """
    Get the current weather for any city using Open-Meteo (free, no API key needed).

    Args:
        city: City name (e.g. "Karachi", "New York", "London").

    Returns:
        Current temperature, wind speed, and weather condition description.
    """
    WMO_CODES = {
        0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Foggy", 48: "Icy fog", 51: "Light drizzle", 53: "Drizzle",
        55: "Heavy drizzle", 61: "Light rain", 63: "Rain", 65: "Heavy rain",
        71: "Light snow", 73: "Snow", 75: "Heavy snow", 80: "Rain showers",
        81: "Heavy showers", 82: "Violent showers", 95: "Thunderstorm",
        96: "Thunderstorm with hail", 99: "Severe thunderstorm with hail",
    }
    try:
        geo = requests.get(
            f"https://geocoding-api.open-meteo.com/v1/search?name={requests.utils.quote(city)}&count=1",
            timeout=10,
        ).json()
        if not geo.get("results"):
            return f"City '{city}' not found."
        r        = geo["results"][0]
        lat, lon = r["latitude"], r["longitude"]
        wx       = requests.get(
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true",
            timeout=10,
        ).json()["current_weather"]
        code = wx.get("weathercode", 0)
        desc = WMO_CODES.get(code, f"Weather code {code}")
        return (
            f"🌤 Weather in {city}:\n"
            f"  Temperature : {wx['temperature']}°C\n"
            f"  Condition   : {desc}\n"
            f"  Wind speed  : {wx['windspeed']} km/h"
        )
    except Exception as e:
        return f"Weather lookup failed: {e}"


# ─────────────────────────────────────────
# 7. General-purpose utilities
# ─────────────────────────────────────────

@function_tool
def summarise_text(text: str, length: str = "short") -> str:
    """
    Summarise any block of text using Gemini.

    Args:
        text:   Text to summarise.
        length: "short" (2-3 sentences), "medium" (one paragraph), or "detailed".

    Returns:
        Summary string.
    """
    instruction = {
        "short":    "in 2-3 sentences",
        "medium":   "in one concise paragraph",
        "detailed": "in a detailed bullet-point list",
    }.get(length, "concisely")
    return _gemini_generate(f"Summarise the following text {instruction}:\n\n{text}").strip()


@function_tool
def extract_structured_data(url: str, data_description: str) -> str:
    """
    Scrape a webpage and use Gemini to extract specific structured data from it.
    More powerful than plain scraping — returns clean, targeted information.

    Args:
        url:              URL of the page to extract data from.
        data_description: What data to extract (e.g. "product prices and names",
                          "contact information", "event dates and locations").

    Returns:
        Structured data extracted from the page as formatted text.
    """
    raw_text = _raw_scrape_website(url)
    if "failed" in raw_text.lower():
        return raw_text
    prompt = (
        f"From the following webpage content, extract: {data_description}\n\n"
        f"Format the output clearly. If the data is not present, say so.\n\n"
        f"Page content:\n{raw_text}"
    )
    return _gemini_generate(prompt).strip()


# ═══════════════════════════════════════════════════════════
# NEW AUTONOMOUS TOOLS — Added for Sunnyridge Solutions
# ═══════════════════════════════════════════════════════════

# ─────────────────────────────────────────
# 8. ICD-10 / CPT Medical Code Lookup
# ─────────────────────────────────────────

@function_tool
def lookup_medical_code(code: str) -> str:
    """
    Look up any ICD-10 diagnosis code or CPT procedure code and return
    a full plain-language explanation. Uses the free CMS / NLM APIs.
    Critical for healthcare billing — no API key required.

    Args:
        code: ICD-10 code (e.g. "E11.9", "J18.9") or CPT code (e.g. "99213", "93000").

    Returns:
        Full description, clinical meaning, billing notes, and related codes.
    """
    code = code.strip().upper()
    result_text = ""

    # Detect type: CPT codes are purely numeric 5-digit; ICD-10 starts with letter
    is_cpt = code.isdigit() and len(code) == 5

    try:
        if is_cpt:
            # Search NLM VSAC / CMS public CPT description via web search
            search = _raw_web_search(f'CPT code {code} description billing medical', num_results=4)
            result_text = search
        else:
            # ICD-10: use the free NLM Clinical Tables API
            url  = "https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search"
            resp = requests.get(
                url,
                params={"sf": "code,name", "terms": code, "maxList": 5},
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()
            # data = [total, [codes], null, [[code, name], ...]]
            entries = data[3] if len(data) > 3 else []
            if entries:
                lines = ["ICD-10 Code Lookup Results:\n"]
                for entry in entries:
                    c, name = entry[0], entry[1]
                    lines.append(f"  Code : {c}\n  Name : {name}")
                result_text = "\n\n".join(lines)
            else:
                # Fallback: web search
                result_text = _raw_web_search(f'ICD-10 code {code} diagnosis description', num_results=4)
    except Exception as e:
        result_text = _raw_web_search(f'medical code {code} description billing', num_results=4)

    # Ask Gemini to produce a clean clinical + billing explanation
    prompt = (
        f"You are a certified medical billing expert. The user looked up medical code: {code}\n\n"
        f"Based on this information:\n{result_text}\n\n"
        f"Provide:\n"
        f"1. Full official code description\n"
        f"2. Plain-language clinical meaning (what condition/procedure this represents)\n"
        f"3. Billing notes (common payers, modifiers, bundling rules if relevant)\n"
        f"4. 2-3 closely related codes the biller should know\n\n"
        f"Be accurate and concise. Format clearly."
    )
    return _gemini_generate(prompt).strip()


# ─────────────────────────────────────────
# 9. PDF Report Generator
# ─────────────────────────────────────────

@function_tool
def generate_pdf_report(title: str, content: str, filename: str = "report") -> str:
    """
    Generate a professional PDF report and return it as a base64-encoded string
    so the frontend can offer it as a direct download link in the chat.
    Uses reportlab (free, no API key needed).

    Args:
        title:    Title of the PDF document.
        content:  Report content. Use newlines for line breaks, '## ' prefix for headers.
        filename: Download filename without extension (default: 'report').

    Returns:
        Special marker string: PDF_DOWNLOAD::<filename>::<base64data>
        or an error message starting with ❌.
    """
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.lib import colors
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
        from reportlab.lib.enums import TA_CENTER
        import re, os, io

        safe_name = re.sub(r'[^\w\-]', '_', filename)

        # Build PDF in memory — no disk write needed
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=inch * 0.9,
            leftMargin=inch * 0.9,
            topMargin=inch * 1.0,
            bottomMargin=inch * 0.9,
        )

        # Sunnyridge brand colours
        OLIVE  = colors.HexColor("#5c5a2e")
        GOLD   = colors.HexColor("#c9a84c")
        CREAM  = colors.HexColor("#f5efe6")
        BROWN  = colors.HexColor("#2c2c1e")
        MUTED  = colors.HexColor("#7a7560")

        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            "SRTitle",
            parent=styles["Title"],
            fontSize=22, leading=28,
            textColor=OLIVE,
            spaceAfter=6,
            alignment=TA_CENTER,
        )
        subtitle_style = ParagraphStyle(
            "SRSub",
            parent=styles["Normal"],
            fontSize=9, textColor=MUTED,
            spaceAfter=16, alignment=TA_CENTER,
        )
        heading_style = ParagraphStyle(
            "SRHeading",
            parent=styles["Heading2"],
            fontSize=13, leading=18,
            textColor=OLIVE,
            spaceBefore=14, spaceAfter=4,
        )
        body_style = ParagraphStyle(
            "SRBody",
            parent=styles["Normal"],
            fontSize=10, leading=16,
            textColor=BROWN,
            spaceAfter=6,
        )

        story = []

        # Header
        story.append(Paragraph("Sunnyridge Solutions", ParagraphStyle(
            "Brand", parent=styles["Normal"],
            fontSize=10, textColor=GOLD,
            alignment=TA_CENTER, spaceAfter=2,
        )))
        story.append(Paragraph(title, title_style))
        from datetime import datetime
        story.append(Paragraph(
            f"Generated on {datetime.now().strftime('%B %d, %Y at %I:%M %p')}",
            subtitle_style,
        ))
        story.append(HRFlowable(width="100%", thickness=1.5, color=GOLD, spaceAfter=14))

        # Parse content
        for line in content.split("\n"):
            stripped = line.strip()
            if not stripped:
                story.append(Spacer(1, 6))
            elif stripped.startswith("## "):
                story.append(Paragraph(stripped[3:], heading_style))
                story.append(HRFlowable(width="40%", thickness=0.5, color=GOLD, spaceAfter=4))
            elif stripped.startswith("- ") or stripped.startswith("• "):
                story.append(Paragraph(f"&bull; {stripped[2:]}", body_style))
            else:
                story.append(Paragraph(stripped, body_style))

        # Footer note
        story.append(Spacer(1, 20))
        story.append(HRFlowable(width="100%", thickness=0.5, color=MUTED, spaceAfter=6))
        story.append(Paragraph(
            "Sunnyridge Solutions · contact@sunnyridgesolutions.com · (203) 368-9932",
            ParagraphStyle("Footer", parent=styles["Normal"],
                           fontSize=8, textColor=MUTED, alignment=TA_CENTER),
        ))

        doc.build(story)

        # Save to a temp folder served by the backend.
        # We avoid passing base64 through Gemini since it truncates large strings.
        _base_dir  = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(_base_dir, "generated_reports")
        os.makedirs(output_dir, exist_ok=True)
        filepath   = os.path.join(output_dir, f"{safe_name}.pdf")
        buffer.seek(0)
        with open(filepath, "wb") as pdf_file:
            pdf_file.write(buffer.read())
        # Return a simple marker with just the filename — no base64 through Gemini
        return f"PDF_DOWNLOAD|||{safe_name}.pdf"

    except ImportError:
        return "❌ reportlab is not installed. Run: pip install reportlab"
    except Exception as e:
        return f"❌ PDF generation failed: {e}"


# ─────────────────────────────────────────
# 10. Job Search
# ─────────────────────────────────────────

@function_tool
def search_jobs(role: str, location: str, num_results: int = 5) -> str:
    """
    Search for open job positions for a given role in a specific area.
    Makes multiple targeted searches across job boards and returns actual listings.

    Args:
        role:        Job title/role to search for (e.g. "Software Engineer").
        location:    City or area (e.g. "Karachi", "Gulshan Karachi").
        num_results: Number of results per search (default 5).

    Returns:
        Actual job listings with titles, companies, locations, and apply links.
    """
    searches = [
        f"{role} jobs {location} rozee.pk 2025",
        f"{role} jobs {location} linkedin 2025",
        f'"{role}" job opening {location} apply now',
        f"{role} hiring {location} Pakistan",
    ]

    # Run all 4 searches in parallel
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures    = [executor.submit(_raw_web_search, q, num_results) for q in searches]
        all_results = [
            f.result() for f in futures
            if f.result() and "failed" not in f.result().lower()
        ]

    combined = "\n\n---\n\n".join(all_results)

    prompt = (
        f"The user wants ACTUAL job listings for '{role}' in '{location}'.\n\n"
        f"From these search results, extract REAL job postings only — "
        f"not suggestions to visit websites.\n\n"
        f"For each real job found, provide:\n"
        f"1. Job Title\n"
        f"2. Company Name\n"
        f"3. Exact Location (street, area, neighbourhood — not just city name)\n"
        f"4. Experience required (if mentioned)\n"
        f"5. Salary (if mentioned)\n"
        f"6. Direct apply link or job URL\n"
        f"7. Company address or office location (if mentioned)\n\n"
        f"Format as a numbered list. If a field is unknown write 'Not mentioned'.\n"
        f"Do NOT say 'visit LinkedIn' or 'search on Indeed' — only list actual jobs found.\n"
        f"Do NOT write just 'Karachi' for location — always include the specific area, "
        f"neighbourhood, or office address if available.\n"
        f"If truly no real listings exist in the results, say so clearly.\n\n"
        f"Search results:\n{combined}"
    )
    return _gemini_generate(prompt).strip()