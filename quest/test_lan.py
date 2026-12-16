"""Run with Windows Python. Exercise the Android networking class and WSL on loopback only."""

from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
import unittest

from . import lan


class TestLan(unittest.TestCase):
    def test_arm_controller(self):
        folder = lan.ROOT / "quest" / "native"
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["javac", "-encoding", "UTF-8", "-d", tmp, "ArmControls.java", "ArmSmoke.java"],
                           cwd=folder, check=True)
            subprocess.run(["java", "-ea", "-cp", tmp, "org.robotnavigator.quest.ArmSmoke"], check=True)

    def test_probe_and_auth(self):
        self.assertIsNone(lan.offer(b"random", "a"*64, "PC"))
        self.assertIsNone(lan.offer(b"RNQ2 short", "a"*64, "PC"))
        self.assertFalse(lan.private("8.8.8.8"))
        self.assertTrue(lan.private("192.168.1.1"))
        relay = lan.Relay("a"*64)
        a,b = socket.socketpair()
        with a,b:
            a.sendall(b"0"*64 + b"P" + b"1"*64)
            relay.session(b, lambda: b"")
            self.assertEqual(lan.receive(a, 2), b"?-")
            self.assertIsNone(relay.digest)
            relay.digest = b"1"*32
            a.sendall(b"0"*64 + b"R")
            relay.session(b, lambda: self.fail("Already paired"))
            self.assertEqual(lan.receive(a, 1), b"-")

    def test_bad_pairing_proof_is_not_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = Path(tmp) / "paired.sha256"
            relay = lan.Relay("a"*64, pairing=saved)
            a, b = socket.socketpair()
            with a, b:
                a.sendall(b"0"*64 + b"P" + b"0"*64 + b"1"*32)
                relay.session(b, lambda: b"123ABC")
                self.assertEqual(lan.receive(a, 9), b"?=123ABC-")
                self.assertFalse(saved.exists())
                self.assertIsNone(relay.digest)

    def test_java_discovery_pairing_stream_and_reconnection(self):
        self.run_stream(False)

    def test_java_grasp_lab(self):
        self.run_stream(True)

    def run_stream(self, bench):
        folder = lan.ROOT / "quest" / "native"
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["javac", "-encoding", "UTF-8", "-d", tmp, "Link.java", "LinkSmoke.java"],
                           cwd=folder, check=True)
            context, fingerprint = lan.certificate(tmp)
            child = lan.start_backend(not bench, bench=bench)
            try:
                for _ in range(30):
                    self.assertIsNone(child.poll())
                    try:
                        with socket.create_connection(("127.0.0.1",8773), .4):
                            break
                    except OSError:
                        time.sleep(.2)
                else:
                    self.fail("Test source did not start")
                with socket.socket() as tcp, socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as udp:
                    tcp.bind(("127.0.0.1",lan.PORT))
                    tcp.listen()
                    tcp.settimeout(15)
                    udp.bind(("127.0.0.1",lan.PORT))
                    stop = threading.Event()

                    class CompetingHost:
                        settimeout = udp.settimeout
                        recvfrom = udp.recvfrom
                        nonces = set()

                        def sendto(self, answer, address):
                            self.nonces.add(answer.split()[1])
                            if len(self.nonces) == 2:
                                # On reconnect a different PC answers first.
                                udp.sendto(answer.replace(fingerprint.encode(), b"0"*64), address)
                            udp.sendto(answer, address)

                    thread = threading.Thread(target=lan.discover, args=(CompetingHost(), fingerprint, stop),
                                              daemon=True)
                    thread.start()
                    proc = subprocess.Popen(["java", "-cp", tmp, "org.robotnavigator.quest.LinkSmoke"] + (["bench"] if bench else []),
                                            stdout=subprocess.PIPE, text=True)
                    try:
                        for index in range(3):
                            context, after_restart = lan.certificate(tmp)
                            self.assertEqual(fingerprint, after_restart)
                            relay = lan.Relay(after_restart, pairing=Path(tmp) / "paired.sha256")
                            self.assertEqual(relay.digest is None, index==0)
                            conn, _ = tcp.accept()
                            conn.settimeout(10)
                            with context.wrap_socket(conn, server_side=True) as tls:
                                def approve():
                                    self.assertNotEqual(index, 1, "Remembered PC should reconnect silently")
                                    return proc.stdout.readline().strip().encode()

                                with self.assertRaises(EOFError):
                                    relay.session(tls, approve)
                        self.assertEqual(proc.wait(timeout=8),0)
                        self.assertEqual(proc.stdout.readline().strip(),"OK")
                    finally:
                        stop.set()
                        thread.join(2)
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait()
                        proc.stdout.close()
            finally:
                child.stdin.close()
                child.wait(timeout=15)


if __name__ == "__main__":
    unittest.main()
