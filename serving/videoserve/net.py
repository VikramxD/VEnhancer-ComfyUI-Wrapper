"""Outbound HTTP to addresses chosen by API callers, kept away from internal networks."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import socket
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

log = logging.getLogger(__name__)
_TIMEOUT = httpx.Timeout(30.0, read=120.0, write=120.0)
_NAT64 = ipaddress.ip_network("64:ff9b::/96")


class FetchError(RuntimeError):
    """The message is shown to the caller."""


def _pin(url: str, *, allow_http: bool) -> tuple[httpx.URL, dict, dict]:
    """Resolve the host once, refuse non-public addresses and connect to exactly that address.

    Checking the name and then letting the client resolve it again would allow a
    DNS answer that changes in between.
    """
    parts = urlsplit(url)
    if parts.scheme not in (("https", "http") if allow_http else ("https",)) or not parts.hostname:
        raise FetchError("the URL must be http or https" if allow_http else "the URL must be https")
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
        answers = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)
    except (OSError, ValueError) as error:
        raise FetchError(f"cannot resolve {parts.hostname}") from error
    addresses = [ipaddress.ip_address(a[4][0].split("%")[0]) for a in answers]
    if not addresses or not all(_public(a) for a in addresses):
        raise FetchError(f"{parts.hostname} is not a public address")
    default = port == (443 if parts.scheme == "https" else 80)
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    headers = {"Host": host if default else f"{host}:{port}"}
    return httpx.URL(url).copy_with(host=str(addresses[0])), headers, {"sni_hostname": parts.hostname}


def _public(address) -> bool:
    mapped = getattr(address, "ipv4_mapped", None)
    address = mapped or address
    if address.version == 6 and (address in _NAT64 or address.sixtofour or address.teredo):
        return False  # these carry an IPv4 address, possibly an internal one
    return address.is_global and not address.is_multicast


def _client() -> httpx.Client:
    # trust_env=False: a proxy would resolve the name itself and bypass the pinning.
    return httpx.Client(timeout=_TIMEOUT, follow_redirects=False, trust_env=False)


def download(url: str, target: Path, *, max_bytes: int) -> int:
    with _client() as client:
        for _ in range(6):
            pinned, headers, extensions = _pin(url, allow_http=True)
            try:
                with client.stream("GET", pinned, headers=headers, extensions=extensions) as response:
                    if response.is_redirect:
                        url = urljoin(url, response.headers["location"])
                        continue
                    if response.status_code != 200:
                        raise FetchError(f"the source URL answered {response.status_code}")
                    return _save(response, target, max_bytes)
            except httpx.HTTPError as error:
                raise FetchError(f"downloading the source failed: {type(error).__name__}") from error
    raise FetchError("the source URL redirects too many times")


def _save(response: httpx.Response, target: Path, max_bytes: int) -> int:
    size = 0
    with open(target, "wb") as handle:
        for chunk in response.iter_bytes(1 << 20):
            size += len(chunk)
            if size > max_bytes:
                raise FetchError(f"the source is larger than the {max_bytes / 2**30:.1f} GiB limit")
            handle.write(chunk)
    if not size:
        raise FetchError("the source URL returned an empty file")
    return size


def upload(path: Path, url: str, content_type: str) -> None:
    """PUT a finished file to a presigned URL."""

    def body():
        with open(path, "rb") as handle:
            while chunk := handle.read(1 << 20):
                yield chunk

    pinned, headers, extensions = _pin(url, allow_http=False)
    headers |= {"Content-Length": str(path.stat().st_size), "Content-Type": content_type}
    try:
        with _client() as client:
            response = client.put(pinned, content=body(), headers=headers, extensions=extensions)
    except httpx.HTTPError as error:
        raise FetchError(f"sending the result to output.put_url failed: {type(error).__name__}") from error
    if response.status_code // 100 != 2:
        raise FetchError(f"output.put_url answered {response.status_code}")


def notify(url: str, payload: dict, secret: str, *, attempts: int = 4) -> bool:
    """POST a signed webhook. Failure is logged, never raised: the job itself is done."""
    body = json.dumps(payload).encode()
    for attempt in range(attempts):
        stamp = str(int(time.time()))
        try:
            pinned, headers, extensions = _pin(url, allow_http=False)
            headers |= {"Content-Type": "application/json"}
            if secret:
                digest = hmac.new(secret.encode(), f"{stamp}.".encode() + body, hashlib.sha256).hexdigest()
                headers |= {"X-Videoserve-Timestamp": stamp, "X-Videoserve-Signature": f"sha256={digest}"}
            with _client() as client:
                status = client.post(pinned, content=body, headers=headers, extensions=extensions).status_code
            if status // 100 == 2:
                return True
            log.warning("webhook answered %d", status)
        except (FetchError, httpx.HTTPError) as error:
            log.warning("webhook failed: %s", type(error).__name__)
        if attempt + 1 < attempts:
            time.sleep(2**attempt)
    return False
