"""The bridge between the Quest (on Wi-Fi) and the app (inside WSL). Started by quest/link.py with Windows' Python:

    python -m quest.lan PORT        PORT = where the app listens on this computer

It answers the headset's search for a PC, checks that it is the paired one, and passes its requests on to the app:
nothing else of the app can be reached this way. It ends when its standard input closes.
"""

import hashlib
import hmac
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time

PORT = 8774
HOME = Path(os.getenv("LOCALAPPDATA") or Path.home() / ".local" / "share") / "RobotNavigator" / "Quest"
PROBE = re.compile(rb"RNQ2 ([0-9a-f]{32})")
TOKEN = re.compile(rb"[0-9a-f]{64}")


def private(ip):
    address = ipaddress.ip_address(ip)
    return address.is_private and not address.is_unspecified and not address.is_multicast


def offer(request, fingerprint, name):
    match = PROBE.fullmatch(request)
    if match:
        label = re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:48] or "PC"
        return b" ".join((b"RNQ2", match[1], fingerprint.encode(), label.encode()))


def discover(udp, fingerprint, stop):
    udp.settimeout(.5)
    while not stop.is_set():
        try:
            data, addr = udp.recvfrom(256)
            answer = offer(data, fingerprint, socket.gethostname())
            if answer and private(addr[0]):
                udp.sendto(answer, addr)
        except OSError:
            continue


def certificate(folder):
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    key, cert = folder / "key.pem", folder / "cert.pem"
    if not key.exists() and not cert.exists():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            command = ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256",
                       "-nodes", "-days", "3650", "-subj", "/CN=Robot Navigator", "-keyout", key.name, "-out", cert.name]
            if os.name == "nt":
                openssl = Path(os.getenv("ProgramFiles", r"C:\Program Files")) / "Git" / "usr" / "bin" / "openssl.exe"
                if openssl.is_file():
                    command[0] = str(openssl)
                else:
                    command = ["wsl.exe", "--cd", temp, "--", *command]
            # (not our own standard input: that is the line to the app, and the two would wait for each other)
            subprocess.run(command, cwd=temp, check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=30)
            (Path(temp) / key.name).replace(key)
            (Path(temp) / cert.name).replace(cert)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert, key)
    fingerprint = hashlib.sha256(ssl.PEM_cert_to_DER_cert(cert.read_text())).hexdigest()
    return context, fingerprint


def receive(conn, size):
    buf = bytearray()
    while len(buf) < size:
        part = conn.recv(size - len(buf))
        if not part:
            raise EOFError
        buf.extend(part)
    return bytes(buf)


class Relay:
    def __init__(self, fingerprint, port, pairing=None):
        self.fingerprint = fingerprint
        self.port = port
        self.pairing = pairing
        self.digest = pairing.read_bytes() if pairing and pairing.exists() else None

    def session(self, conn, approve, live=None):
        if conn.family == socket.AF_INET:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024 * 1024)
        token = receive(conn, 64)
        if not TOKEN.fullmatch(token):
            return
        mode = receive(conn, 1)
        digest = hashlib.sha256(token).digest()
        if mode not in (b"P", b"R") or (self.digest is not None and not hmac.compare_digest(self.digest, digest)):
            conn.sendall(b"-")
            return
        if self.digest is None or mode == b"P":
            conn.sendall(b"?")
            # Commit before the operator enters the code. Only a PC that received
            # the headset's random code from the operator can obtain the salt.
            commitment = receive(conn, 64)
            code = approve()
            if not re.fullmatch(rb"[0-9A-F]{6}", code):
                conn.sendall(b"-")
                return
            conn.sendall(b"=" + code)
            salt = receive(conn, 32)
            expected = hashlib.sha256(self.fingerprint.encode() + token + code + salt).hexdigest().encode()
            if not hmac.compare_digest(commitment, expected):
                conn.sendall(b"-")
                return
            if self.pairing:
                pending = self.pairing.with_suffix(".tmp")
                pending.write_bytes(digest)
                pending.replace(self.pairing)
            self.digest = digest
        conn.sendall(b"+")
        if live is not None:
            live.set()
        conn.settimeout(8)
        backend = http.client.HTTPConnection("127.0.0.1", self.port, timeout=6)
        try:
            while True:
                size, = struct.unpack(">I", receive(conn, 4))
                if not 0 < size <= 2048:
                    return
                payload = receive(conn, size)
                backend.request("POST", "/quest/frame", payload, {"Content-Type": "application/json"})
                response = backend.getresponse()
                packet = response.read()
                if response.status != 200:
                    packet = json.dumps({"error": response.status}).encode()
                    conn.sendall(struct.pack(">i", -len(packet)) + packet)
                    return
                conn.sendall(struct.pack(">I", len(packet)) + packet)
        finally:
            backend.close()


class App:
    """What the bridge and the app tell each other."""

    def __init__(self, port):
        self.port = port

    def tell(self, timeout=5, **what):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("POST", "/quest/bridge", json.dumps(what), {"Content-Type": "application/json"})
            return json.loads(conn.getresponse().read())
        except (OSError, ValueError, http.client.HTTPException):
            return {}
        finally:
            conn.close()

    def code(self):
        """The six characters the headset shows, typed into the app by somebody who sees them."""
        return str(self.tell(timeout=115, event="code").get("code", "")).encode()


def run(app, home, stop, port=PORT, host=""):
    context, fingerprint = certificate(home)
    relay = Relay(fingerprint, app.port, pairing=home / "paired.sha256")
    live = threading.Event()

    def report():
        while not stop.is_set():
            if app.tell(event="state", connected=live.is_set(), paired=relay.digest is not None).get("forget"):
                relay.pairing.unlink(missing_ok=True)
                relay.digest = None
            stop.wait(1)
    with socket.socket() as tcp, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        tcp.bind((host, port))
        udp.bind((host, port))
        tcp.listen(3)
        tcp.settimeout(.5)
        for job in (report, lambda: discover(udp, fingerprint, stop)):
            threading.Thread(target=job, daemon=True).start()
        while not stop.is_set():
            try:
                conn, addr = tcp.accept()
            except socket.timeout:
                continue
            with conn:
                if not private(addr[0]):
                    continue
                conn.settimeout(5)
                try:
                    with context.wrap_socket(conn, server_side=True) as secure:
                        relay.session(secure, app.code, live)
                except (EOFError, OSError, http.client.HTTPException):
                    pass
                finally:
                    live.clear()


def main():
    stop = threading.Event()

    def watch():
        sys.stdin.buffer.read()
        stop.set()
        time.sleep(3)
        os._exit(0)                                   # (a headset may still be holding on)
    threading.Thread(target=watch, daemon=True).start()
    try:
        run(App(int(sys.argv[1])), HOME, stop)
    except OSError as e:
        sys.exit(f"port {PORT} is in use, or blocked ({e})")


if __name__ == "__main__":
    main()
