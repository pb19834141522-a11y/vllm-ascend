"""Expose only Chat Completions from the host-loopback model to Pier."""

import argparse
from contextlib import suppress
import hmac
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import select
import socket
from socketserver import ThreadingUnixStreamServer
from threading import Event, Thread
import time


def cancel_on_disconnect(client_fd, upstream, finished, disconnected):
    poller = select.poll()
    # The sandbox relay sends a write-side FIN when its HTTP client leaves.
    poller.register(client_fd, select.POLLRDHUP | select.POLLHUP | select.POLLERR)
    while not finished.is_set():
        if poller.poll(100):
            if not finished.is_set():
                disconnected.set()
                with suppress(OSError):
                    upstream.shutdown(socket.SHUT_RDWR)
            return


def main():
    parser = argparse.ArgumentParser()
    listener = parser.add_mutually_exclusive_group(required=True)
    listener.add_argument("--bind")
    listener.add_argument("--unix-socket", type=Path)
    parser.add_argument("--port", type=int, default=80)
    parser.add_argument("--upstream-port", type=int, required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    args = parser.parse_args()
    authorization = f"Bearer {args.key_file.read_text().strip()}"

    class Gateway(BaseHTTPRequestHandler):
        def address_string(self):
            return "unix" if args.unix_socket else super().address_string()

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            if not hmac.compare_digest(
                self.headers.get("Authorization", "").encode(), authorization.encode()
            ):
                self.send_error(401)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 64 * 1024 * 1024:
                    self.send_error(413)
                    return
                body = self.rfile.read(size)
                value = json.loads(body)
                if value.get("temperature") != 0 or value.get("stream"):
                    self.send_error(400, "Expected temperature=0 and non-streaming")
                    return
            except (ValueError, AttributeError):
                self.send_error(400)
                return

            start = time.monotonic()
            upstream = HTTPConnection("127.0.0.1", args.upstream_port, timeout=10800)
            finished, disconnected = Event(), Event()
            try:
                upstream.connect()
                Thread(
                    target=cancel_on_disconnect,
                    args=(self.connection.fileno(), upstream.sock, finished, disconnected),
                    daemon=True,
                ).start()
                upstream.request("POST", self.path, body, {"Content-Type": "application/json"})
                with upstream.getresponse() as result:
                    status = result.status
                    content_type = result.getheader("Content-Type", "application/json")
                    payload = result.read()
            except (OSError, HTTPException):
                if disconnected.is_set():
                    print(json.dumps({
                        "event": "upstream_cancelled",
                        "wall_seconds": round(time.monotonic() - start, 3),
                    }), flush=True)
                else:
                    with suppress(OSError):
                        self.send_error(502)
                return
            finally:
                finished.set()
                upstream.close()
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                print(json.dumps({
                    "status": status,
                    "wall_seconds": round(time.monotonic() - start, 3),
                    "message_count": len(value.get("messages", [])),
                    "max_tokens": value.get("max_tokens"),
                }), flush=True)
            except ConnectionError:
                return

    if args.unix_socket:
        with ThreadingUnixStreamServer(str(args.unix_socket), Gateway) as server:
            args.unix_socket.chmod(0o600)
            print(f"Listening on Unix socket {args.unix_socket}", flush=True)
            server.serve_forever()
    else:
        with ThreadingHTTPServer((args.bind, args.port), Gateway) as server:
            print(f"Listening on {args.bind}:{args.port}", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    main()
