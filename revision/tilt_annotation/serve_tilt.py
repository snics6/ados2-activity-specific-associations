"""Serve the trunk-tilt rating tool on this machine only (first review round, December 2026).

    ADOS_ROOT=/absolute/path python3 -I revision/tilt_annotation/serve_tilt.py   # then open http://127.0.0.1:8765/

Serves only annotate_tilt.html and the clips in $ADOS_ROOT/tilt_annotation/media/clips_v1/ (written by
revision/r1_tilt_episodes.py; never manifest/), bound to 127.0.0.1, so nothing leaves this machine. Every answer is
written at once to $ADOS_ROOT/tilt_annotation/ratings/tilt_annotation_<rater>_pass<n>.tsv (same columns as the tool's
TSV export), and the tool reads that file back when it is opened again.

Adapted on 2026-12-15 from the study's copy (sha256 59b1a6ea5123fb3e...): the clips and the ratings are under
$ADOS_ROOT/tilt_annotation/ instead of beside this file; nothing else changed.
"""

import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HTML = Path(__file__).resolve().parent / "annotate_tilt.html"
if not os.environ.get("ADOS_ROOT"):
    sys.exit("set ADOS_ROOT to the data root")
BASE = Path(os.environ["ADOS_ROOT"]).expanduser().resolve() / "tilt_annotation"
CLIPS = BASE / "media" / "clips_v1"
RATINGS = BASE / "ratings"
HEADER = "item_id\tcategory\trecognized\tnote\tannotator\tpass\tanswered_at"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
LOCK = threading.Lock()                      # one write at a time


def ratings_path(q):
    annot = (q.get("annot") or [""])[0]
    pas = (q.get("pass") or [""])[0]
    if not re.fullmatch(r"[A-Za-z0-9]{1,8}", annot) or pas not in ("1", "2"):
        return None
    return RATINGS / f"tilt_annotation_{annot}_pass{pas}.tsv"


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body=b"", ctype="text/plain; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/annotate_tilt.html"):
            return self.send(200, HTML.read_bytes(), "text/html; charset=utf-8")
        m = re.fullmatch(r"/media/clips_v1/(items\.json|e_[0-9a-f]+\.mp4)", u.path)
        if m and (CLIPS / m.group(1)).is_file():
            ctype = "application/json" if m.group(1).endswith(".json") else "video/mp4"
            return self.send(200, (CLIPS / m.group(1)).read_bytes(), ctype)
        if u.path == "/ratings":
            p = ratings_path(parse_qs(u.query))
            if p is None:
                return self.send(400, b"bad rater or pass")
            return self.send(200, p.read_bytes(), "text/tab-separated-values") if p.is_file() else self.send(404)
        return self.send(404)

    def do_POST(self):
        u = urlparse(self.path)
        p = ratings_path(parse_qs(u.query)) if u.path == "/save" else None
        n = int(self.headers.get("Content-Length") or 0)
        if p is None or not 0 < n < 1_000_000:
            return self.send(400, b"bad request")
        text = self.rfile.read(n).decode("utf-8")
        if not text.startswith(HEADER + "\n"):
            return self.send(400, b"bad header")
        with LOCK:
            RATINGS.mkdir(exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, p)
        return self.send(200, b"saved")

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    print(f"open http://127.0.0.1:{PORT}/  (ratings are saved to {RATINGS})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
