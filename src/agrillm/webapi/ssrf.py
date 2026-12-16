"""SSRF protection, redirect re-validation, robots.txt check, and capped HTTP fetch."""

from __future__ import annotations

import ipaddress
import socket
from typing import Callable, Optional
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx

USER_AGENT = "AgriLLM-ResearchBot/1.0 (+https://github.com/agrillm)"
MAX_REDIRECTS = 4


class SSRFBlockedError(ValueError):
    """Raised when a URL targets a forbidden scheme or private/local network."""


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_safe_url(
    url: str,
    resolver: Optional[Callable[[str], list[str]]] = None,
    allow_unresolved: bool = False,
) -> str:
    """Validate http/https URL and block localhost, private, and link-local IP ranges."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https"):
        raise SSRFBlockedError(f"Forbidden URL scheme: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise SSRFBlockedError("Credentials in URL are not allowed")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise SSRFBlockedError("Missing URL hostname")
    if host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal", ".localhost")):
        raise SSRFBlockedError(f"Forbidden local hostname: {host}")

    # Direct IP literal check
    try:
        ipaddress.ip_address(host)
        if _is_forbidden_ip(host):
            raise SSRFBlockedError(f"Forbidden IP address: {host}")
        return parsed.geturl()
    except ValueError:
        pass

    # DNS resolution check
    if resolver is not None:
        ips = resolver(host)
    else:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
            ips = list({info[4][0] for info in infos})
        except socket.gaierror as exc:
            if allow_unresolved:
                return parsed.geturl()
            raise SSRFBlockedError(f"DNS resolution failed for {host}: {exc}") from exc

    if not ips:
        raise SSRFBlockedError(f"No IP addresses resolved for {host}")
    for ip_str in ips:
        if _is_forbidden_ip(ip_str):
            raise SSRFBlockedError(f"Resolved IP {ip_str} for {host} is in a forbidden range")
    return parsed.geturl()


def _check_robots_allowed(url: str, client: httpx.Client) -> bool:
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    try:
        validate_safe_url(robots_url)
        resp = client.get(robots_url, headers={"User-Agent": USER_AGENT}, timeout=4.0)
        if resp.status_code >= 400:
            return True
        rp = RobotFileParser()
        rp.parse(resp.text.splitlines())
        return rp.can_fetch(USER_AGENT, url)
    except SSRFBlockedError:
        return False
    except Exception:
        return True


def safe_fetch_html(
    url: str,
    max_bytes: int = 1_500_000,
    timeout: float = 10.0,
    check_robots: bool = True,
    client: Optional[httpx.Client] = None,
) -> tuple[str, str]:
    """
    Fetch an HTML page with SSRF validation on every redirect hop,
    robots.txt compliance, size cap, and timeout.
    Returns (final_url, html_text).
    """
    current_url = validate_safe_url(url)
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=timeout, follow_redirects=False)

    try:
        for _ in range(MAX_REDIRECTS + 1):
            if check_robots and not _check_robots_allowed(current_url, client):
                raise SSRFBlockedError(f"Blocked by robots.txt: {current_url}")

            with client.stream(
                "GET",
                current_url,
                headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
                timeout=timeout,
            ) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("location")
                    if not loc:
                        raise ValueError("Redirect without Location header")
                    next_url = urljoin(current_url, loc)
                    current_url = validate_safe_url(next_url)
                    continue

                resp.raise_for_status()
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes(chunk_size=16384):
                    total += len(chunk)
                    if total > max_bytes:
                        chunks.append(chunk[: max_bytes - (total - len(chunk))])
                        break
                    chunks.append(chunk)
                raw = b"".join(chunks)
                encoding = resp.encoding or "utf-8"
                return current_url, raw.decode(encoding, errors="replace")

        raise ValueError("Too many redirects")
    finally:
        if own_client:
            client.close()
