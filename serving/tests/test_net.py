import hashlib
import hmac
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from videoserve import net


@pytest.mark.parametrize("address", [
    "127.0.0.1", "10.0.0.8", "172.16.4.4", "192.168.1.1", "169.254.169.254", "100.64.0.1", "0.0.0.0", "224.0.0.1",
    "::1", "fd00::1", "fe80::1", "::ffff:127.0.0.1", "64:ff9b::a9fe:a9fe", "2002:7f00:1::1",
])
def test_internal_addresses_are_refused(monkeypatch, tmp_path, address):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_, **__: [(0, 0, 0, "", (address, 443))])
    with pytest.raises(net.FetchError, match="not a public address"):
        net.download("https://rebind.example/a.mp4", tmp_path / "a", max_bytes=10)


def test_one_internal_answer_is_enough_to_refuse(monkeypatch, tmp_path):
    answers = [(0, 0, 0, "", (a, 443)) for a in ("93.184.216.34", "10.0.0.1")]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_, **__: answers)
    with pytest.raises(net.FetchError):
        net.download("https://mixed.example/a.mp4", tmp_path / "a", max_bytes=10)


def test_connection_goes_to_the_checked_address(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_, **__: [(0, 0, 0, "", ("93.184.216.34", 443))])
    url, headers, extensions = net._pin("https://media.example/a.mp4?sig=1", allow_http=False)
    assert str(url) == "https://93.184.216.34/a.mp4?sig=1"
    assert headers == {"Host": "media.example"} and extensions == {"sni_hostname": "media.example"}


@pytest.fixture
def server(monkeypatch):
    """A local server; only its own port counts as public, so redirects elsewhere are still checked."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/inside":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"x" * 100)

        def do_POST(self):
            seen.append((dict(self.headers), self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        do_PUT = do_POST

        def log_message(self, *_):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    public = net._public
    monkeypatch.setattr(net, "_public", lambda a: str(a) == "127.0.0.1" or public(a))
    yield f"http://127.0.0.1:{httpd.server_port}", seen
    httpd.shutdown()


def test_download_limits_and_redirects(server, tmp_path):
    base, _ = server
    assert net.download(f"{base}/a", tmp_path / "a", max_bytes=100) == 100
    with pytest.raises(net.FetchError, match="larger than"):
        net.download(f"{base}/a", tmp_path / "b", max_bytes=99)
    with pytest.raises(net.FetchError, match="not a public address"):
        net.download(f"{base}/inside", tmp_path / "c", max_bytes=100)


def test_upload_and_signed_webhook(server, tmp_path, monkeypatch):
    base, seen = server
    pin = net._pin
    monkeypatch.setattr(net, "_pin", lambda url, *, allow_http: pin(url, allow_http=True))
    (tmp_path / "out.mp4").write_bytes(b"video")
    net.upload(tmp_path / "out.mp4", f"{base}/put", "video/mp4")
    assert seen[0][1] == b"video" and "Transfer-Encoding" not in seen[0][0]
    assert net.notify(f"{base}/hook", {"id": "1"}, "secret")
    headers, body = seen[1]
    signed = headers["X-Videoserve-Timestamp"].encode() + b"." + body
    expected = hmac.new(b"secret", signed, hashlib.sha256).hexdigest()
    assert headers["X-Videoserve-Signature"] == f"sha256={expected}" and json.loads(body) == {"id": "1"}


def test_secrets_are_only_sent_over_https():
    with pytest.raises(net.FetchError, match="must be https"):
        net._pin("http://example.com/hook", allow_http=False)
