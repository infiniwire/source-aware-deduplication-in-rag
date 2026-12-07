"""Find, read, and cache news articles."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
from ipaddress import ip_address
import json
import re
import socket
import sqlite3
import ssl
from pathlib import Path
from threading import Lock
from time import monotonic, time
from urllib.parse import parse_qs, parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
from xml.etree import ElementTree

import certifi
from lxml import html
import requests
from trafilatura import bare_extraction
import urllib3

USER_AGENT = "NewsEvidenceCheck/1.0 (article evidence reader)"
MAX_HTML_BYTES = 2_000_000
MAX_BODY_CHARS = 20_000
TRACKERS = {"fbclid", "gclid", "mc_cid", "mc_eid", "igshid", "at_medium", "at_campaign"}
SAFE_TYPES = {"text/html", "application/xhtml+xml", "text/plain"}
WIRE_NAMES = {
    "Reuters": r"\breuters\b",
    "Associated Press": r"\bassociated press\b|\bap news\b|^ap$",
    "AFP": r"\bagence france.presse\b|\bafp\b",
    "Canadian Press": r"\bthe canadian press\b|\bcanadian press\b",
}


class ArticleError(Exception):
    """A page could not be used as a public news source."""


@dataclass(slots=True)
class Article:
    url: str
    title: str
    publisher: str
    date: str = ""
    author: str = ""
    text: str = ""
    status: str = "Read"
    canonical: str = ""
    wire: str = ""
    primary_links: tuple[str, ...] = ()

    def to_record(self):
        return asdict(self)


def normal_url(url: str) -> str:
    """Keep meaningful URL parameters, and accept only ordinary web links."""
    try:
        raw = url.strip()
        if not raw or re.search(r"[\x00-\x20\x7f\\]", raw):
            raise ValueError("Invalid URL characters")
        parts = urlsplit(raw)
        scheme = parts.scheme.lower()
        host = (parts.hostname or "").rstrip(".").encode("idna").decode("ascii")
        port = parts.port
        default_port = 443 if scheme == "https" else 80
        if (
            scheme not in {"http", "https"}
            or not host
            or "%" in host
            or parts.username is not None
            or parts.password is not None
            or (port is not None and port != default_port)
        ):
            raise ValueError("Invalid public URL")
    except (ValueError, UnicodeError) as exc:
        raise ArticleError("Enter a public HTTP or HTTPS article link.") from exc
    query = urlencode([
        (name, value)
        for name, value in parse_qsl(parts.query, keep_blank_values=True)
        if not name.lower().startswith("utm_") and name.lower() not in TRACKERS
    ])
    authority = f"[{host}]" if ":" in host else host
    return urlunsplit((scheme, authority, parts.path or "/", query, ""))


def public_ips(host, port):
    """Reject private DNS answers, then connect to the checked addresses."""
    try:
        addresses = dict.fromkeys(
            row[4][0] for row in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        )
    except OSError as exc:
        raise ArticleError("Publisher host could not be resolved.") from exc
    if not addresses or any(
        not ip_address(address).is_global or ip_address(address).is_multicast
        for address in addresses
    ):
        raise ArticleError("Only public publisher addresses can be fetched.")
    # Prefer IPv4 on machines without IPv6 connectivity.
    return sorted(addresses, key=lambda address: ":" in address)


def open_public(url):
    parts = urlsplit(url)
    host = parts.hostname
    port = 443 if parts.scheme == "https" else 80
    resource = urlunsplit(("", "", parts.path, parts.query, ""))
    headers = {
        "Host": parts.netloc,
        "User-Agent": USER_AGENT,
        "Accept": "text/html, application/xhtml+xml, text/plain;q=0.8",
        "Accept-Encoding": "identity",
    }
    for address in public_ips(host, port)[:3]:
        if parts.scheme == "https":
            pool = urllib3.HTTPSConnectionPool(
                address, port=port, server_hostname=host, assert_hostname=host,
                ssl_context=ssl.create_default_context(cafile=certifi.where()),
            )
        else:
            pool = urllib3.HTTPConnectionPool(address, port=port)
        try:
            response = pool.request(
                "GET", resource, headers=headers, redirect=False,
                preload_content=False, retries=False, timeout=urllib3.Timeout(connect=4, read=6),
            )
            return pool, response
        except (urllib3.exceptions.HTTPError, OSError):
            pool.close()
    raise ArticleError("Publisher did not respond.")


def fetch_public(url, *, check_robots=True, max_bytes=MAX_HTML_BYTES):
    url = normal_url(url)
    started = monotonic()
    for _ in range(5):
        if check_robots and not publisher_allows(url):
            raise ArticleError("Publisher does not allow automated reading.")
        pool, response = open_public(url)
        try:
            status = response.status
            mime = response.headers.get("Content-Type", "").partition(";")[0].lower().strip()
            if status in {301, 302, 303, 307, 308} and response.headers.get("Location"):
                url = normal_url(urljoin(url, response.headers["Location"]))
                continue
            if status == 200 and mime in SAFE_TYPES:
                size = response.headers.get("Content-Length", "")
                if size.isdecimal() and int(size) > max_bytes:
                    raise ArticleError("Publisher response is too large.")
                data = bytearray()
                for chunk in response.stream(16_384, decode_content=True):
                    if len(data) + len(chunk) > max_bytes or monotonic() - started > 20:
                        raise ArticleError("Publisher response exceeded the reading limit.")
                    data.extend(chunk)
                return url, status, bytes(data)
            return url, status, b""
        except (urllib3.exceptions.HTTPError, OSError) as exc:
            raise ArticleError("Publisher response could not be read.") from exc
        finally:
            response.close()
            pool.close()
    raise ArticleError("Publisher redirected too many times.")


@lru_cache(maxsize=256)
def read_robots(origin):
    rules = RobotFileParser()
    try:
        _, status, data = fetch_public(
            origin + "/robots.txt", check_robots=False, max_bytes=300_000,
        )
    except ArticleError:
        return None
    if status in {401, 403}:
        rules.disallow_all = True
    elif status == 200 and data:
        rules.parse(data.decode("utf-8", "replace").splitlines())
    else:
        return None
    return rules


def publisher_allows(url):
    parts = urlsplit(url)
    rules = read_robots(f"{parts.scheme}://{parts.netloc}")
    return rules is None or rules.can_fetch(USER_AGENT, url)


def publisher_name(url):
    return (urlsplit(url).hostname or "").removeprefix("www.")


def article_lineage(page, url, author, body):
    """Read explicit credits and attribution links without following them."""
    canonical = url
    upstream = []
    try:
        root = html.fromstring(page)
        declared = root.xpath("//link[@rel='canonical']/@href")
        if declared:
            canonical = normal_url(urljoin(url, declared[0]))
        for anchor in root.xpath("//p/a[@href]"):
            context = anchor.getparent().text_content()
            if not re.search(
                r"according to|first reported|original report|in (?:a|the) (?:statement|announcement)",
                context, re.I,
            ):
                continue
            try:
                target = normal_url(urljoin(url, anchor.get("href")))
            except ArticleError:
                continue
            if publisher_name(target) != publisher_name(url) and len(urlsplit(target).path) > 5:
                upstream.append(target)
    except (ArticleError, ValueError, html.etree.Error):
        pass
    wire = next(
        (name for name, pattern in WIRE_NAMES.items() if re.search(pattern, author or "", re.I)),
        "",
    )
    if not wire:
        # A dateline credit is stronger than a reference buried in a story.
        first_line = body[:200].splitlines()[0] if body else ""
        for name, pattern in WIRE_NAMES.items():
            if re.search(r"\((?:" + pattern + r")\)", first_line, re.I):
                wire = name
                break
    if not wire and re.search(r"\bThis report by The Canadian Press was first published\b", body[-650:], re.I):
        wire = "Canadian Press"
    return canonical, wire, tuple(dict.fromkeys(upstream))[:8]


def ctv_article_metadata(page, url):
    """Return the public article metadata when CTV's page layout hides it from extraction."""
    host = publisher_name(url)
    if host != "ctvnews.ca" and not host.endswith(".ctvnews.ca"):
        return {}
    try:
        scripts = html.fromstring(page).xpath("//script[@type='application/ld+json']/text()")
    except (ValueError, html.etree.Error):
        return {}
    for script in scripts:
        try:
            metadata = json.loads(script)
        except ValueError:
            continue
        if (
            isinstance(metadata, dict) and metadata.get("@type") == "NewsArticle"
            and metadata.get("isAccessibleForFree") is True
            and isinstance(metadata.get("articleBody"), str)
            and len(metadata["articleBody"].strip()) >= 160
        ):
            return metadata
    return {}


def read_article(url, title=""):
    url = normal_url(url)
    label = title or publisher_name(url)
    try:
        final_url, status, page = fetch_public(url)
        if status != 200 or not page:
            reason = f"Publisher returned HTTP {status}" if status != 200 else "No readable HTML"
            return Article(final_url, label, publisher_name(final_url), status=reason)
        if not re.search(rb"<(?:html|body|article|main|p)(?:\s|>)", page[:40_000], re.I):
            return Article(final_url, label, publisher_name(final_url), status="No article HTML")
        extraction = bare_extraction(
            page, url=final_url, include_comments=False, include_tables=False,
            favor_precision=True, with_metadata=True,
        )
        body = (extraction.text or "").strip() if extraction else ""
        author = (extraction.author or "") if extraction else ""
        title = (extraction.title or label) if extraction else label
        date = (extraction.date or "") if extraction else ""
        if len(body) < 160:
            metadata = ctv_article_metadata(page, final_url)
            if metadata:
                body = metadata["articleBody"].strip()
                if isinstance(metadata.get("headline"), str) and metadata["headline"].strip():
                    title = metadata["headline"].strip()
                published = metadata.get("datePublished")
                if isinstance(published, str) and re.match(r"\d{4}-\d{2}-\d{2}", published):
                    date = published[:10]
                authors = metadata.get("author")
                if isinstance(authors, list):
                    names = [item.get("name") for item in authors if isinstance(item, dict)]
                    author = ", ".join(name for name in names if isinstance(name, str) and name) or author
        canonical, wire, upstream = article_lineage(page, final_url, author, body)
        if len(body) < 160:
            return Article(
                final_url, title, publisher_name(final_url), date=date,
                status="Article body unavailable", canonical=canonical,
            )
        return Article(
            final_url, title, publisher_name(final_url), date,
            author, body[:MAX_BODY_CHARS], canonical=canonical, wire=wire,
            primary_links=upstream,
        )
    except (ArticleError, ValueError, html.etree.Error) as exc:
        return Article(url, label, publisher_name(url), status=str(exc)[:150])


def collect_articles(candidates, cached_reader, *, limit=12):
    """Read different sites concurrently while keeping discovery order."""
    unique = {}
    for title, url in candidates:
        try:
            unique.setdefault(normal_url(url), title)
        except ArticleError:
            continue
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda item: cached_reader(*item), list(unique.items())[:limit]))
    return list({item.url: item for item in reversed(results)}.values())[::-1]


# Publisher feeds and news indexes

GDELT = "https://api.gdeltproject.org/api/v2/doc/doc"
BING_NEWS = "https://www.bing.com/news/search"
STOP = set("a an are as at be been by did do does for from has have how in is it of on or that the this to was were what when where which who will with would".split())
SEARCH_STOP = set("about after before into never not over than their them then they through".split())
GDELT_LOCK = Lock()
GD_NOT_BEFORE = 0.0


@dataclass(frozen=True, slots=True)
class Outlet:
    domains: tuple[str, ...]
    feeds: tuple[str, ...]


OUTLETS = {
    "CBC News": Outlet(("cbc.ca",), (
        "https://www.cbc.ca/webfeed/rss/rss-canada",
        "https://www.cbc.ca/webfeed/rss/rss-topstories",
    )),
    "CTV News": Outlet(("ctvnews.ca",), (
        "https://www.ctvnews.ca/arc/outboundfeeds/rss/?outputType=xml",
        "https://www.ctvnews.ca/arc/outboundfeeds/rss/category/canada/?outputType=xml",
    )),
    "Global News": Outlet(("globalnews.ca",), (
        "https://globalnews.ca/feed/",
        "https://globalnews.ca/canada/feed/",
        "https://globalnews.ca/bc/feed/",
    )),
    "CityNews": Outlet(("citynews.ca",), (
        "https://toronto.citynews.ca/feed/",
        "https://vancouver.citynews.ca/feed/",
    )),
    "BBC News": Outlet(("bbc.com", "bbc.co.uk"), (
        "https://feeds.bbci.co.uk/news/rss.xml",
        "https://feeds.bbci.co.uk/news/world/rss.xml",
        "https://feeds.bbci.co.uk/news/technology/rss.xml",
    )),
    "The Guardian": Outlet(("theguardian.com",), (
        "https://www.theguardian.com/world/rss",
        "https://www.theguardian.com/technology/rss",
        "https://www.theguardian.com/business/rss",
    )),
    "Al Jazeera": Outlet(("aljazeera.com",), (
        "https://www.aljazeera.com/xml/rss/all.xml",
    )),
    "NPR": Outlet(("npr.org",), (
        "https://feeds.npr.org/1001/rss.xml",
        "https://feeds.npr.org/1004/rss.xml",
    )),
    "PBS News": Outlet(("pbs.org",), (
        "https://www.pbs.org/newshour/feeds/rss/headlines",
        "https://www.pbs.org/newshour/feeds/rss/world",
    )),
    "ABC News": Outlet(("abcnews.com", "abcnews.go.com"), (
        "https://abcnews.go.com/abcnews/topstories",
        "https://abcnews.go.com/abcnews/internationalheadlines",
    )),
}


@dataclass(slots=True)
class Discovery:
    links: list[tuple[str, str]]
    detail: str = ""
    unavailable_outlets: frozenset[str] = frozenset()


def outlet_name(url):
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    return next((
        name for name, outlet in OUTLETS.items()
        if any(host == domain or host.endswith(f".{domain}") for domain in outlet.domains)
    ), None)


def terms(text):
    words = re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", text.casefold())
    return list(dict.fromkeys(word for word in words if word not in STOP))


def search_terms(text):
    # Keep the full claim for Qwen. Search for the topic and retrieve either side.
    words = terms(text.replace("’", "'").replace("-", " "))
    return list(dict.fromkeys(word.removesuffix("'s") for word in words if word not in SEARCH_STOP))


def domain_filter(outlets, operator):
    domains = [f"{operator}:{domain}" for name in outlets for domain in OUTLETS[name].domains]
    return domains[0] if len(domains) == 1 else f"({' OR '.join(domains)})"


def gdelt_search(query, outlets):
    global GD_NOT_BEFORE
    with GDELT_LOCK:
        if monotonic() < GD_NOT_BEFORE:
            return [], "Searched recent publisher feeds."
        GD_NOT_BEFORE = monotonic() + 6
    try:
        response = requests.get(GDELT, params={
            "query": f"{query} {domain_filter(outlets, 'domain')} sourcelang:english",
            "mode": "artlist", "format": "json", "maxrecords": 60,
            "timespan": "30d", "sort": "HybridRel",
        }, timeout=(3, 7))
        response.raise_for_status()
        links = [
            (row.get("title", ""), row["url"])
            for row in response.json().get("articles", [])
            if row.get("url")
        ]
        return links, "Searched the news index and recent publisher feeds."
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 429:
            with GDELT_LOCK:
                GD_NOT_BEFORE = monotonic() + 30
        return [], "Searched recent publisher feeds. The news index was unavailable."
    except (requests.RequestException, ValueError):
        return [], "Searched recent publisher feeds. The news index was unavailable."


def feed_items(url, params=None):
    try:
        with requests.get(url, params=params, timeout=(3, 5), stream=True) as response:
            response.raise_for_status()
            chunks = bytearray()
            for chunk in response.iter_content(chunk_size=8192):
                chunks.extend(chunk)
                if len(chunks) > 700_000:
                    return None
        root = ElementTree.fromstring(chunks)
        channel = root.find("channel")
        if channel is None:
            return None
        return [
            (item.findtext("title") or "", item.findtext("link") or "",
             item.findtext("description") or "")
            for item in channel.findall("item")
        ]
    except (requests.RequestException, ElementTree.ParseError):
        return None


def bing_news_items(query, outlets):
    rows = feed_items(BING_NEWS, {"q": f"{query} {domain_filter(outlets, 'site')}", "format": "rss"})
    if rows is None:
        return None
    articles = []
    for title, link, summary in rows:
        try:
            parts = urlsplit(link)
        except ValueError:
            continue
        if parts.hostname == "www.bing.com" and parts.path == "/news/apiclick.aspx":
            link = parse_qs(parts.query).get("url", [""])[0]
        articles.append((title, link, summary))
    return articles


def ranked_links(candidates, keywords, outlets):
    ranked = {name: {} for name in outlets}
    query_words = set(keywords[:10])
    threshold = min(3, len(query_words) // 3 + 1)
    for title, url, summary in candidates:
        headline_hits = len(query_words.intersection(search_terms(title)))
        total_hits = len(query_words.intersection(search_terms(title + " " + summary)))
        if not headline_hits or total_hits < threshold:
            continue
        try:
            url = normal_url(url)
        except ArticleError:
            continue
        name = outlet_name(url)
        if name not in ranked:
            continue
        score = headline_hits * 3 + total_hits
        previous_score, _ = ranked[name].get(url, (0, ""))
        if score > previous_score:
            ranked[name][url] = (score, title)

    best = [
        [(title, url) for url, (_, title) in sorted(rows.items(), key=lambda item: -item[1][0])[:2]]
        for rows in ranked.values()
    ]
    # Keep each outlet's best match ahead of the second matches.
    return [rows[rank] for rank in range(2) for rows in best if len(rows) > rank]


def discover(query, outlets):
    keywords = search_terms(query)
    if not keywords:
        return Discovery([], "Enter English search terms or add article links.")
    if not outlets:
        return Discovery([])

    query = " ".join(keywords[:5])
    feeds = {url: name for name in outlets for url in OUTLETS[name].feeds}
    available = set()
    candidates = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        index_result = pool.submit(gdelt_search, query, outlets)
        for url, result in zip(feeds, pool.map(feed_items, feeds)):
            if result is not None:
                available.add(feeds[url])
                candidates.extend(result)
        links, detail = index_result.result()
    candidates.extend((title, url, "") for title, url in links)
    ordered = ranked_links(candidates, keywords, outlets)
    if not ordered:
        fallback = bing_news_items(query, outlets)
        if fallback is not None:
            ordered = ranked_links(fallback, keywords, outlets)
            detail = "Searched Bing News after the initial search returned no matches."
        else:
            detail = f"{detail} Bing News was unavailable."
    return Discovery(ordered, detail, frozenset(set(outlets) - available))


# Cache for fetched articles and model replies

class Cache:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS cache ("
                "key TEXT PRIMARY KEY, value TEXT NOT NULL, expires REAL NOT NULL)"
            )
            db.execute("DELETE FROM cache WHERE expires <= ?", (time(),))

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            yield db

    def get(self, key):
        with self.connect() as db:
            row = db.execute(
                "SELECT value FROM cache WHERE key = ? AND expires > ?", (key, time()),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key, value, seconds):
        with self.connect() as db:
            db.execute(
                "INSERT INTO cache VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, expires=excluded.expires",
                (key, json.dumps(value, ensure_ascii=False), time() + seconds),
            )

    def article(self, url, title=""):
        key = "article:v3:" + url
        cached = self.get(key)
        if cached is not None:
            return Article(**cached)
        article = read_article(url, title)
        self.put(key, article.to_record(), 1800 if article.text else 120)
        return article
