"""Prepare static assets for the browser-only PS-4 OCR WASM demo (`web/assets/`).

Extracts build-time PS-4 Rev. 2018 template & bounding boxes from
`regional-observer-workbook`, downloads pinned open-source WASM runtimes
(`onnxruntime-web`, `@techstark/opencv-js`), precomputes template keypoints and
descriptors for both ORB (1500, full scale) and BRISK (2000, half scale) using
the exact bundled `opencv.js` WASM binary (zero version drift), and copies the
locally exported PARSeq-tiny INT8 ONNX models and FAO config files.

Usage:
    .venv/bin/python export_web_assets.py
    .venv/bin/python export_web_assets.py --no-fixtures   # lean Cloudflare Pages deploy
"""

from __future__ import annotations

import argparse
import base64
import functools
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.form_original import load, load_bounding_boxes, load_schema

from free_text import (
    FREE_TEXT_FIELD_SPECS,
    PPOCR_DET_FILENAME,
    PPOCR_DICT_FILENAME,
    PPOCR_REC_FILENAME,
    ensure_ppocrv6_models,
)

REPO_DIR = Path(__file__).resolve().parent
MODELS_DIR = REPO_DIR / "models"
WEB_ASSETS_DIR = REPO_DIR / "web" / "assets"

ORT_VERSION = "1.21.0"
OPENCV_VERSION = "4.10.0-release.1"

ORB_MAX_FEATURES = 1500
BRISK_MAX_FEATURES = 2000
BRISK_SCALE = 0.5

VENDOR_DOWNLOADS: list[tuple[str, str]] = [
    (
        f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/ort.wasm.min.mjs",
        "vendor/ort/ort.wasm.min.mjs",
    ),
    (
        f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/ort-wasm-simd-threaded.mjs",
        "vendor/ort/ort-wasm-simd-threaded.mjs",
    ),
    (
        f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/ort-wasm-simd-threaded.wasm",
        "vendor/ort/ort-wasm-simd-threaded.wasm",
    ),
    (
        f"https://cdn.jsdelivr.net/npm/@techstark/opencv-js@{OPENCV_VERSION}/dist/opencv.js",
        "vendor/opencv/opencv.js",
    ),
]


def _sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _download(url: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and not force:
        print(f"  [cached] {dest.relative_to(REPO_DIR)} ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [fetch]  {url} -> {dest.relative_to(REPO_DIR)}")
    req = urllib.request.Request(url, headers={"User-Agent": "ps4-ocr-demo/export_web_assets"})
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)
    print(f"           saved ({dest.stat().st_size / 1e6:.2f} MB)")


def export_ps4_template_and_bboxes(assets_dir: Path) -> tuple[np.ndarray, int, int]:
    """Dump PS-4 Rev. 2018 grayscale template PNG and sample-data bbox grid JSON."""
    template = load(revision=Revision.v2018, form_name=FormName.PS4)
    if template.ndim != 2:
        raise ValueError(f"Expected 2D grayscale template, got shape {template.shape}")
    height, width = int(template.shape[0]), int(template.shape[1])

    template_path = assets_dir / "ps4_2018_template.png"
    template_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(template_path), template)
    if not ok:
        raise RuntimeError(f"Failed to write {template_path}")
    print(
        f"  [export] {template_path.relative_to(REPO_DIR)} "
        f"({width}x{height} uint8, {template_path.stat().st_size / 1e3:.1f} KB)"
    )

    bbox_grid = load_bounding_boxes(
        revision=Revision.v2018, form_name=FormName.PS4, bbox_name="sample-data"
    )
    if bbox_grid.ndim != 3 or bbox_grid.shape[2] != 4:
        raise ValueError(f"Unexpected bbox shape: {bbox_grid.shape}")
    rows, cols, _ = bbox_grid.shape
    schema = load_schema(revision=Revision.v2018, form_name=FormName.PS4)
    schema_regions = schema.get("regions", {})
    exported_regions: dict[str, dict] = {}
    for col_idx in range(1, 7):
        for sp in ("skj", "yft", "bet"):
            rname = f"col-{col_idx}-{sp}"
            if rname in schema_regions:
                r = schema_regions[rname]
                exported_regions[rname] = {
                    "kind": "grid",
                    "rows": int(r["rows"]),
                    "cols": int(r["cols"]),
                    "columnLabels": list(r.get("columnLabels", ["count", "sum"])),
                    "grid": r["grid"],
                }
    if "page-totals" in schema_regions:
        pt = schema_regions["page-totals"]
        exported_regions["page-totals"] = {
            "kind": "grid",
            "rows": int(pt["rows"]),
            "cols": int(pt["cols"]),
            "grid": pt["grid"],
        }
    for region_name, _, _, _ in FREE_TEXT_FIELD_SPECS:
        if region_name in schema_regions:
            rf = schema_regions[region_name]
            exported_regions[region_name] = {
                "kind": "field",
                "box": list(rf["box"]),
            }

    payload = {
        "revision": Revision.v2018.value,
        "form": FormName.PS4.value,
        "bboxName": "sample-data",
        "width": width,
        "height": height,
        "rows": int(rows),
        "cols": int(cols),
        "pairCount": int(cols // 2),
        "grid": bbox_grid.astype(int).tolist(),
        "regions": exported_regions,
    }
    bbox_path = assets_dir / "ps4_2018_bboxes.json"
    bbox_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(
        f"  [export] {bbox_path.relative_to(REPO_DIR)} "
        f"(shape {rows}x{cols}x4 + {len(exported_regions)} checksum regions)"
    )
    return template, width, height


# ---------------------------------------------------------------------------
# Build-time template feature precomputation (ORB 1500 + half-scale BRISK 2000)
# ---------------------------------------------------------------------------

def _find_chrome_binary() -> str | None:
    for candidate in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


class _MinimalCDP:
    """Tiny stdlib-only RFC6455 WebSocket client to run opencv.js in headless Chrome."""

    def __init__(self, ws_url: str) -> None:
        rest = ws_url[5:]
        host_port, path = rest.split("/", 1)
        host, port_s = host_port.split(":")
        self.sock = socket.create_connection((host, int(port_s)), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET /{path} HTTP/1.1\r\n"
            f"Host: {host_port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            resp += self.sock.recv(4096)
        if b" 101 " not in resp:
            raise RuntimeError(f"WebSocket handshake failed: {resp[:200]!r}")
        self.buf = resp.split(b"\r\n\r\n", 1)[1]
        self.next_id = 1

    def _send(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _read_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("WebSocket closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def _recv_msg(self) -> dict:
        fragments = []
        while True:
            b1, b2 = self._read_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else b""
            data = self._read_exact(length)
            if masked:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:
                raise EOFError("WebSocket close frame")
            if opcode == 0x9:
                self.sock.sendall(b"\x8a\x00")
                continue
            fragments.append(data)
            if fin:
                return json.loads(b"".join(fragments).decode("utf-8"))

    def call(self, method: str, params: dict | None = None, timeout: float = 60.0) -> dict:
        cid = self.next_id
        self.next_id += 1
        self._send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.sock.settimeout(max(0.5, deadline - time.time()))
            msg = self._recv_msg()
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result", {})
        raise TimeoutError(f"CDP timeout waiting for {method}")

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def _precompute_features_via_opencv_js(assets_dir: Path, chrome_bin: str) -> dict:
    """Compute ORB(1500) + half-scale BRISK(2000) using the exact bundled opencv.js WASM."""
    http_port = _pick_free_port()
    debug_port = _pick_free_port()
    handler = functools.partial(_QuietHandler, directory=str(assets_dir))
    server = ThreadingHTTPServer(("127.0.0.1", http_port), handler)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    tmp_dir = tempfile.mkdtemp(prefix="ps4-precompute-")
    chrome = subprocess.Popen(
        [
            chrome_bin,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            f"--remote-debugging-port={debug_port}",
            f"--user-data-dir={tmp_dir}",
            f"http://127.0.0.1:{http_port}/manifest.json",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        ws_url = None
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{debug_port}/json", timeout=2) as r:
                    for t in json.loads(r.read()):
                        if t.get("type") == "page" and "webSocketDebuggerUrl" in t:
                            ws_url = t["webSocketDebuggerUrl"]
                            break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.15)
        if not ws_url:
            raise RuntimeError("Headless Chrome CDP did not start in time")

        cdp = _MinimalCDP(ws_url)
        try:
            cdp.call("Runtime.enable")
            base = f"http://127.0.0.1:{http_port}"
            js = f"""
            (async () => {{
              const workerCode = `
                importScripts('{base}/vendor/opencv/opencv.js');
                function toBase64(uint8) {{
                  let s = '';
                  const chunk = 0x8000;
                  for (let i = 0; i < uint8.length; i += chunk) {{
                    s += String.fromCharCode.apply(null, uint8.subarray(i, i + chunk));
                  }}
                  return btoa(s);
                }}
                async function run(cv) {{
                  if (cv.then) delete cv.then;
                  const blob = await (await fetch('{base}/ps4_2018_template.png')).blob();
                  const bmp = await createImageBitmap(blob);
                  const w = bmp.width, h = bmp.height;
                  const canvas = new OffscreenCanvas(w, h);
                  const ctx = canvas.getContext('2d');
                  ctx.drawImage(bmp, 0, 0);
                  const rgba = ctx.getImageData(0, 0, w, h).data;
                  bmp.close();

                  const rgbaMat = new cv.Mat(h, w, cv.CV_8UC4);
                  rgbaMat.data.set(rgba);
                  const gray = new cv.Mat();
                  cv.cvtColor(rgbaMat, gray, cv.COLOR_RGBA2GRAY);
                  rgbaMat.delete();

                  const emptyMask = new cv.Mat();

                  // 1. Full-scale ORB ({ORB_MAX_FEATURES})
                  const orb = new cv.ORB({ORB_MAX_FEATURES});
                  const orbKps = new cv.KeyPointVector();
                  const orbDesc = new cv.Mat();
                  orb.detectAndCompute(gray, emptyMask, orbKps, orbDesc);
                  const orbCount = orbKps.size();
                  const orbPts = new Float32Array(orbCount * 2);
                  for (let i = 0; i < orbCount; i++) {{
                    const pt = orbKps.get(i).pt;
                    orbPts[2 * i] = pt.x;
                    orbPts[2 * i + 1] = pt.y;
                  }}
                  const orbPayload = {{
                    algorithm: 'orb',
                    scale: 1.0,
                    maxFeatures: {ORB_MAX_FEATURES},
                    count: orbCount,
                    descRows: orbDesc.rows,
                    descCols: orbDesc.cols,
                    descType: orbDesc.type(),
                    pointsB64: toBase64(new Uint8Array(orbPts.buffer)),
                    descriptorsB64: toBase64(new Uint8Array(orbDesc.data)),
                  }};
                  orb.delete(); orbKps.delete(); orbDesc.delete();

                  // 2. Half-scale BRISK ({BRISK_MAX_FEATURES} top keypoints by response)
                  const halfW = Math.round(w * {BRISK_SCALE});
                  const halfH = Math.round(h * {BRISK_SCALE});
                  const sx = halfW / w;
                  const sy = halfH / h;
                  const halfGray = new cv.Mat();
                  cv.resize(gray, halfGray, new cv.Size(halfW, halfH), 0, 0, cv.INTER_AREA);

                  const brisk = new cv.BRISK(30, 3, 1.0);
                  const briskAll = new cv.KeyPointVector();
                  brisk.detect(halfGray, briskAll, emptyMask);
                  const totalDetected = briskAll.size();
                  const ranked = new Array(totalDetected);
                  for (let i = 0; i < totalDetected; i++) {{
                    ranked[i] = {{ i, r: briskAll.get(i).response }};
                  }}
                  ranked.sort((a, b) => b.r - a.r);
                  const keepN = Math.min({BRISK_MAX_FEATURES}, totalDetected);
                  const briskTop = new cv.KeyPointVector();
                  for (let j = 0; j < keepN; j++) {{
                    briskTop.push_back(briskAll.get(ranked[j].i));
                  }}
                  const briskDesc = new cv.Mat();
                  brisk.compute(halfGray, briskTop, briskDesc);

                  const briskCount = briskTop.size();
                  const briskPts = new Float32Array(briskCount * 2);
                  for (let i = 0; i < briskCount; i++) {{
                    const pt = briskTop.get(i).pt;
                    // Store keypoints in full-resolution template coordinates
                    briskPts[2 * i] = pt.x / sx;
                    briskPts[2 * i + 1] = pt.y / sy;
                  }}
                  const briskPayload = {{
                    algorithm: 'brisk',
                    scale: {BRISK_SCALE},
                    maxFeatures: {BRISK_MAX_FEATURES},
                    briskParams: {{ thresh: 30, octaves: 3, patternScale: 1.0 }},
                    count: briskCount,
                    descRows: briskDesc.rows,
                    descCols: briskDesc.cols,
                    descType: briskDesc.type(),
                    pointsB64: toBase64(new Uint8Array(briskPts.buffer)),
                    descriptorsB64: toBase64(new Uint8Array(briskDesc.data)),
                  }};

                  brisk.delete(); briskAll.delete(); briskTop.delete(); briskDesc.delete();
                  halfGray.delete(); emptyMask.delete(); gray.delete();

                  postMessage({{ width: w, height: h, algorithms: {{ orb: orbPayload, brisk: briskPayload }} }});
                }}
                if (typeof cv.Mat === 'function') run(cv);
                else cv.then(run);
              `;
              const w = new Worker(URL.createObjectURL(new Blob([workerCode], {{ type: 'application/javascript' }})));
              const out = await new Promise((resolve, reject) => {{
                w.onmessage = (e) => resolve(e.data);
                w.onerror = (e) => reject(new Error(e.message));
              }});
              w.terminate();
              return out;
            }})()
            """
            res = cdp.call(
                "Runtime.evaluate",
                {"expression": js, "returnByValue": True, "awaitPromise": True},
                timeout=60.0,
            )
            if "exceptionDetails" in res:
                raise RuntimeError(f"opencv.js feature precompute failed: {res['exceptionDetails']}")
            return res["result"]["value"]
        finally:
            cdp.close()
    finally:
        chrome.terminate()
        try:
            chrome.wait(timeout=5)
        except Exception:
            chrome.kill()
        server.shutdown()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _precompute_features_via_python(template: np.ndarray, width: int, height: int) -> dict:
    """Fallback when Chrome is unavailable: precompute available detectors in Python OpenCV."""
    algorithms: dict[str, dict] = {}

    orb = cv2.ORB_create(ORB_MAX_FEATURES)
    kps, desc = orb.detectAndCompute(template, None)
    pts = np.array([kp.pt for kp in kps], dtype="<f4")
    algorithms["orb"] = {
        "algorithm": "orb",
        "scale": 1.0,
        "maxFeatures": ORB_MAX_FEATURES,
        "count": int(len(kps)),
        "descRows": int(desc.shape[0]),
        "descCols": int(desc.shape[1]),
        "descType": 0,  # CV_8UC1
        "pointsB64": base64.b64encode(pts.tobytes()).decode("ascii"),
        "descriptorsB64": base64.b64encode(np.ascontiguousarray(desc, dtype=np.uint8).tobytes()).decode("ascii"),
    }

    if hasattr(cv2, "BRISK_create"):
        half_w = round(width * BRISK_SCALE)
        half_h = round(height * BRISK_SCALE)
        sx, sy = half_w / width, half_h / height
        half = cv2.resize(template, (half_w, half_h), interpolation=cv2.INTER_AREA)
        brisk = cv2.BRISK_create(30, 3, 1.0)
        kps_all = sorted(brisk.detect(half, None), key=lambda k: k.response, reverse=True)[:BRISK_MAX_FEATURES]
        kps_b, desc_b = brisk.compute(half, kps_all)
        pts_b = np.array([[kp.pt[0] / sx, kp.pt[1] / sy] for kp in kps_b], dtype="<f4")
        algorithms["brisk"] = {
            "algorithm": "brisk",
            "scale": BRISK_SCALE,
            "maxFeatures": BRISK_MAX_FEATURES,
            "briskParams": {"thresh": 30, "octaves": 3, "patternScale": 1.0},
            "count": int(len(kps_b)),
            "descRows": int(desc_b.shape[0]),
            "descCols": int(desc_b.shape[1]),
            "descType": 0,
            "pointsB64": base64.b64encode(pts_b.tobytes()).decode("ascii"),
            "descriptorsB64": base64.b64encode(np.ascontiguousarray(desc_b, dtype=np.uint8).tobytes()).decode("ascii"),
        }

    return {"width": width, "height": height, "algorithms": algorithms}


def export_precomputed_template_features(
    assets_dir: Path, template: np.ndarray, width: int, height: int
) -> None:
    chrome_bin = _find_chrome_binary()
    if chrome_bin:
        raw = _precompute_features_via_opencv_js(assets_dir, chrome_bin)
        generator = f"opencv.js@{OPENCV_VERSION}"
    else:
        raw = _precompute_features_via_python(template, width, height)
        generator = f"opencv-python@{cv2.__version__}"

    payload = {
        "revision": Revision.v2018.value,
        "form": FormName.PS4.value,
        "width": raw["width"],
        "height": raw["height"],
        "generator": generator,
        "algorithms": raw["algorithms"],
    }
    out_path = assets_dir / "ps4_2018_template_features.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    summary = ", ".join(
        f"{k}={v['count']}x{v['descCols']}B@{v['scale']}x"
        for k, v in payload["algorithms"].items()
    )
    print(
        f"  [export] {out_path.relative_to(REPO_DIR)} "
        f"({out_path.stat().st_size / 1e3:.1f} KB, {generator}: {summary})"
    )


def copy_models_and_configs(assets_dir: Path, include_fixtures: bool) -> None:
    ensure_ppocrv6_models(MODELS_DIR)
    required_models = [
        "parseq_tiny_fao_vocab_int8.onnx",
        "parseq_tiny_ar_int8.onnx",
        "metadata.json",
        PPOCR_DET_FILENAME,
        PPOCR_REC_FILENAME,
        PPOCR_DICT_FILENAME,
    ]
    missing = [name for name in required_models if not (MODELS_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing exported model files in {MODELS_DIR}: {missing}. "
            "Run `.venv-export/bin/python export_models.py` first."
        )

    models_dest = assets_dir / "models"
    models_dest.mkdir(parents=True, exist_ok=True)
    for name in required_models:
        src = MODELS_DIR / name
        dst = models_dest / name
        shutil.copy2(src, dst)
        print(f"  [copy]   {dst.relative_to(REPO_DIR)} ({dst.stat().st_size / 1e6:.2f} MB)")

    for rel in ("fao_vocab.txt", "fao_priors.json", "clc_test_scan.png", "output.csv"):
        src = REPO_DIR / rel
        dst = assets_dir / rel
        shutil.copy2(src, dst)
        print(f"  [copy]   {dst.relative_to(REPO_DIR)}")

    fixtures_dst = assets_dir / "fixtures" / "empty_lengths"
    if include_fixtures:
        fixtures_src = REPO_DIR / "fixtures" / "empty_lengths"
        if fixtures_dst.exists():
            shutil.rmtree(fixtures_dst)
        shutil.copytree(fixtures_src, fixtures_dst)
        print(f"  [copy]   {fixtures_dst.relative_to(REPO_DIR)} (20 anonymized crops + metadata.csv)")
    elif fixtures_dst.exists():
        shutil.rmtree(fixtures_dst)


def write_manifest(assets_dir: Path) -> None:
    core_files = [
        "ps4_2018_template_features.json",
        "ps4_2018_bboxes.json",
        "fao_vocab.txt",
        "fao_priors.json",
        "clc_test_scan.png",
        "models/metadata.json",
        "models/parseq_tiny_fao_vocab_int8.onnx",
        "models/parseq_tiny_ar_int8.onnx",
        f"models/{PPOCR_DET_FILENAME}",
        f"models/{PPOCR_REC_FILENAME}",
        f"models/{PPOCR_DICT_FILENAME}",
        "vendor/ort/ort.wasm.min.mjs",
        "vendor/ort/ort-wasm-simd-threaded.mjs",
        "vendor/ort/ort-wasm-simd-threaded.wasm",
        "vendor/opencv/opencv.js",
    ]
    entries = {}
    total_bytes = 0
    for rel in core_files:
        p = assets_dir / rel
        size = p.stat().st_size
        total_bytes += size
        entries[rel] = {"bytes": size, "sha256": _sha256_short(p)}

    version_hash = hashlib.sha256(
        json.dumps(entries, sort_keys=True).encode("utf-8")
    ).hexdigest()[:10]
    manifest = {
        "cacheVersion": f"ps4-ocr-{version_hash}",
        "ortVersion": ORT_VERSION,
        "opencvVersion": OPENCV_VERSION,
        "totalBytes": total_bytes,
        "files": entries,
    }
    manifest_path = assets_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"  [write]  {manifest_path.relative_to(REPO_DIR)} "
        f"(cacheVersion={manifest['cacheVersion']}, total={total_bytes / 1e6:.2f} MB)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build static assets for the browser PS-4 OCR demo.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=WEB_ASSETS_DIR,
        help="Destination directory for static web assets (default: web/assets).",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download vendor WASM files even if already cached locally.",
    )
    parser.add_argument(
        "--no-fixtures",
        action="store_true",
        help="Exclude fixtures/empty_lengths/ from web/assets (leaner production deploy).",
    )
    args = parser.parse_args()

    print(f"Preparing browser assets in {args.out_dir}...")
    template, width, height = export_ps4_template_and_bboxes(args.out_dir)
    copy_models_and_configs(args.out_dir, include_fixtures=not args.no_fixtures)
    for url, rel_dest in VENDOR_DOWNLOADS:
        _download(url, args.out_dir / rel_dest, force=args.force_download)
    # Write preliminary manifest so headless Chrome can load a small page on the temp server
    (args.out_dir / "manifest.json").write_text("{}", encoding="utf-8")
    export_precomputed_template_features(args.out_dir, template, width, height)
    write_manifest(args.out_dir)
    print("Done.")


if __name__ == "__main__":
    main()
