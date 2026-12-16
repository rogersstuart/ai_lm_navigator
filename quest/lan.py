"""Windows LAN endpoint for the standalone Quest client. Only /frame crosses into WSL."""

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
ROOT = Path(__file__).resolve().parent.parent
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
            subprocess.run(command, cwd=temp, check=True, stdout=subprocess.DEVNULL)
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
    def __init__(self, fingerprint, port=8773, pairing=None):
        self.fingerprint = fingerprint
        self.port = port
        self.pairing = pairing
        self.digest = pairing.read_bytes() if pairing and pairing.exists() else None

    def session(self, conn, approve):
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
        conn.settimeout(8)
        backend = http.client.HTTPConnection("127.0.0.1", self.port, timeout=6)
        try:
            while True:
                size, = struct.unpack(">I", receive(conn, 4))
                if not 0 < size <= 2048:
                    return
                payload = receive(conn, size)
                backend.request("POST", "/frame", payload, {"Content-Type": "application/json"})
                response = backend.getresponse()
                packet = response.read()
                if response.status != 200:
                    packet = json.dumps({"error": response.status}).encode()
                    conn.sendall(struct.pack(">i", -len(packet)) + packet)
                    return
                conn.sendall(struct.pack(">I", len(packet)) + packet)
        finally:
            backend.close()


def approve():
    return input("Enter the 6 characters shown inside your Quest (blank to reject): ").strip().upper().encode()


def run_host(child):
    context, fingerprint = certificate(HOME)
    relay = Relay(fingerprint, pairing=HOME / "paired.sha256")
    if relay.digest:
        print("Waiting for the paired Quest. Use Forget Quest.bat to switch headsets.")
    stop = threading.Event()
    with socket.socket() as tcp, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        tcp.bind(("", PORT))
        udp.bind(("", PORT))
        tcp.listen(3)
        tcp.settimeout(.5)
        threading.Thread(target=discover, args=(udp, fingerprint, stop), daemon=True).start()
        print(f"Open Robot Navigator on Quest. Waiting on LAN port {PORT} (UDP + TCP).", flush=True)
        try:
            while child.poll() is None:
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
                            relay.session(secure, approve)
                    except (EOFError, OSError, http.client.HTTPException):
                        pass
        finally:
            stop.set()


def start_backend(check, watch=False, bench=False):
    profile = os.getenv("NAV_QUEST_PROFILE", "balanced")
    if profile not in ("smooth", "balanced", "detail"):
        raise ValueError("Unknown Quest profile")
    module = "quest.bench" if bench else "quest.watch" if watch else "quest.check" if check else "quest.server"
    args = [sys.executable, "-B", "-m", module]
    if os.name == "nt":
        args = ["wsl.exe", "--cd", str(ROOT), "--", "bash", "-c",
                'export NAV_QUEST_PIPE=1 NAV_QUEST_PROFILE=' + profile +
                '; exec "${NAV_VENV:-$HOME/.venvs/ai_lm_navigator}/bin/python" -B -m ' + module]
    # Refuse to forward an unrelated service that already owns the local port.
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", 8773)) == 0:
            sys.exit("Port 8773 is busy. Close the other Quest console first.")
    return subprocess.Popen(args, cwd=ROOT, stdin=subprocess.PIPE, env={**os.environ, "NAV_QUEST_PIPE":"1"})


def main():
    if "--forget" in sys.argv:
        (HOME / "paired.sha256").unlink(missing_ok=True)
        print("Pairing cleared. Restart the LAN host to pair again.")
        return
    child = start_backend("--check" in sys.argv[1:], "--watch" in sys.argv[1:], "--bench" in sys.argv[1:])
    try:
        while child.poll() is None:
            try:
                with socket.create_connection(("127.0.0.1", 8773), .4):
                    break
            except OSError:
                time.sleep(.3)
        if child.poll() is None:
            run_host(child)
    except KeyboardInterrupt:
        pass
    finally:
        child.stdin.close()
        child.wait()
    if child.returncode:
        raise SystemExit(child.returncode)


if __name__ == "__main__":
    main()
