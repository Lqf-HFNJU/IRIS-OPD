r"""Serve one frozen teacher on a local or allocated cluster endpoint.

Examples:
    python -m iris_opd.teachers.server --task U --model /models/Qwen2.5-VL-72B-Instruct \
        --student-model /models/BAGEL-7B-MoT --port 29805
    python -m iris_opd.teachers.server --task G --model /models/Z-Image --port 29806
    python -m iris_opd.teachers.server --task E --model /models/FLUX.1-Kontext-dev --port 29807

Input image paths must be accessible on the teacher host. CUDA_VISIBLE_DEVICES selects
reserved GPUs; the understanding teacher distributes its weights over the visible GPUs.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

from .client import PROTOCOL, MAX_REQUEST_BYTES, MAX_REPLY_BYTES, InvalidTeacherSignal, encode, decode


def create_server(handler, *, task, host="127.0.0.1", port=0, max_pending=256):
    """Build an HTTP server whose model calls execute one at a time."""
    if task not in {"U", "G", "E"} or not host or max_pending < 1:
        raise ValueError("Invalid teacher server configuration")
    model_lock = threading.Lock()
    slots = threading.BoundedSemaphore(max_pending)
    health = {"protocol": PROTOCOL, "task": task, "ready": True}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def reply(self, status, payload, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, json.dumps(health).encode(), "application/json")
            else:
                self.reply(404, b"not_found", "text/plain")

        def do_POST(self):
            if self.path != "/query":
                self.reply(404, b"not_found", "text/plain")
                return
            if not slots.acquire(blocking=False):
                self.reply(503, b"teacher_queue_full", "text/plain")
                return
            request = {}
            try:
                self.connection.settimeout(1800)
                size = int(self.headers.get("Content-Length", "-1"))
                if not 0 < size <= MAX_REQUEST_BYTES:
                    raise ValueError("Invalid teacher request length")
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise ValueError("Incomplete teacher request")
                decoded = decode(raw)
                if not isinstance(decoded, dict):
                    raise ValueError("Teacher request must be a dictionary")
                request = decoded
                if (request.get("protocol") != PROTOCOL or request.get("task") != task
                        or not request.get("request_id")):
                    raise ValueError("Invalid teacher request envelope")
                condition = request.get("condition", {})
                if not isinstance(condition.get("prompt"), str) or not condition["prompt"].strip():
                    raise ValueError("A teacher query needs a nonempty prompt")
                with model_lock:
                    result = handler(request)
                result = dict(result, ok=True)
            except InvalidTeacherSignal as error:
                result = {"ok": True, "valid": False, "invalid_reason": str(error)}
            except Exception as error:
                result = {"ok": False, "error": type(error).__name__ + ": " + str(error)}
            finally:
                slots.release()
            result.update(protocol=PROTOCOL, request_id=request.get("request_id"), task=task)
            payload = encode(result)
            if len(payload) > MAX_REPLY_BYTES:
                payload = encode({"protocol": PROTOCOL, "request_id": request.get("request_id"),
                                  "task": task, "ok": False,
                                  "error": "Teacher reply exceeds the 512 MiB limit"})
            self.reply(200, payload, "application/octet-stream")

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = max_pending * 2

    return Server((host, int(port)), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["U", "G", "E"], required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--student-model", type=Path,
                        help="BAGEL checkpoint/tokenizer directory; required by the U teacher")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--context-budget", type=int, default=32768)
    parser.add_argument("--max-memory-gib", type=float,
                        help="optional weight-placement limit per visible GPU for the U teacher")
    parser.add_argument("--max-pending", type=int, default=256)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error("--model must be a local checkpoint directory")
    if args.task == "U" and (args.student_model is None or not args.student_model.is_dir()):
        parser.error("U requires --student-model with BAGEL's tokenizer")
    if args.max_pending < 1 or args.cpu_threads < 1 or args.context_budget < 1:
        parser.error("Queue, thread and context limits must be positive")
    if args.task != "U" and args.max_memory_gib is not None:
        parser.error("--max-memory-gib applies only to the U teacher")
    import torch
    torch.set_num_threads(args.cpu_threads)
    if args.task == "U":
        from .understanding import UnderstandingTeacher
        teacher = UnderstandingTeacher(args.model, args.student_model, device=args.device,
                                       context_budget=args.context_budget,
                                       max_memory_gib=args.max_memory_gib)
    elif args.task == "G":
        from .generation import GenerationTeacher
        teacher = GenerationTeacher(args.model, device=args.device)
    else:
        from .editing import EditingTeacher
        teacher = EditingTeacher(args.model, device=args.device)
    server = create_server(teacher, task=args.task, host=args.host, port=args.port,
                           max_pending=args.max_pending)
    print(json.dumps({"ready": True, "task": args.task, "host": args.host,
                      "port": server.server_address[1]}), flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
