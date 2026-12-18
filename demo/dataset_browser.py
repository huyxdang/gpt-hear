"""Explore an exported VoiceAssistant-400K subset on localhost."""

import argparse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit


SPLITS = ("train", "dev")
PAGE_SIZE = 24


def load_dataset(root):
    rows = []
    audio_files = {}
    for split in SPLITS:
        manifest = root / f"{split}.jsonl"
        if not manifest.is_file():
            continue
        for line in manifest.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            audio = (root / row["audio_path"]).resolve()
            if not audio.is_relative_to(root) or audio.suffix != ".flac" or not audio.is_file():
                raise ValueError(f"Invalid or missing audio for {row['id']} in {manifest.name}.")
            if row["id"] in audio_files:
                raise ValueError(f"Duplicate dataset ID {row['id']}.")
            audio_files[row["id"]] = audio
            public = {key: row[key] for key in ("id", "question", "answer", "audio_seconds", "source_split")}
            rows.append({**public, "split": split})
    if not rows:
        raise ValueError("No train.jsonl or dev.jsonl examples found in the dataset directory.")
    return rows, audio_files


def create_server(root, port):
    root = root.resolve()
    rows, audio_files = load_dataset(root)
    page = Path(__file__).with_name("dataset_browser.html").read_bytes()
    counts = Counter(row["split"] for row in rows)
    sources = sorted({row["source_split"] for row in rows})
    searchable = [(row, f"{row['question']}\n{row['answer']}\n{row['id']}".casefold()) for row in rows]

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, payload, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self, result):
            self.send_bytes(json.dumps(result, ensure_ascii=False).encode(), "application/json")

        def send_audio(self, file):
            audio = file.read_bytes()
            size = len(audio)
            byte_range = self.headers.get("Range")
            start, stop = 0, size
            if byte_range:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", byte_range)
                if match and match[1]:
                    start = int(match[1])
                    stop = min(size, int(match[2]) + 1) if match[2] else size
                elif match and match[2]:
                    start = max(0, size - int(match[2]))
                else:
                    self.send_error(416, "Unsupported byte range")
                    return
                if start >= stop:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(206 if byte_range else 200)
            self.send_header("Content-Type", "audio/flac")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(stop - start))
            if byte_range:
                self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{size}")
            self.end_headers()
            self.wfile.write(audio[start:stop])

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                self.send_bytes(page, "text/html; charset=utf-8")
            elif url.path == "/api/dataset":
                self.send_json({"name": root.name, "counts": counts, "sources": sources})
            elif url.path == "/api/examples":
                query = parse_qs(url.query)
                split = query.get("split", [""])[0]
                source = query.get("source", [""])[0]
                search = query.get("q", [""])[0].strip().casefold()
                try:
                    index = max(0, int(query.get("page", ["0"])[0]))
                except ValueError:
                    self.send_error(400, "Invalid page")
                    return
                matching = [
                    row for row, content in searchable
                    if (not split or row["split"] == split)
                    and (not source or row["source_split"] == source)
                    and search in content
                ]
                start = index * PAGE_SIZE
                self.send_json({"total": len(matching), "page_size": PAGE_SIZE, "rows": matching[start:start + PAGE_SIZE]})
            elif url.path.startswith("/audio/"):
                file = audio_files.get(url.path.removeprefix("/audio/"))
                if file is None:
                    self.send_error(404, "Unknown audio clip")
                else:
                    self.send_audio(file)
            else:
                self.send_error(404)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Directory containing manifests and audio/")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    try:
        server = create_server(args.dataset, args.port)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    with server:
        print(f"VoiceAssistant browser running at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
