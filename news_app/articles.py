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


