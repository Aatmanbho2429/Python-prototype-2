"""
Tile Design Similarity Search — desktop app (pywebview).

Pick a query image, pick a folder, and it ranks every image in that folder
by how closely it matches the query's texture (Gabor + Gram-matrix), then
geometrically verifies the top candidates with SIFT + RANSAC to tell you
whether the query is *actually* embedded in a candidate (and exactly where).

Run:
    python app.py

Every search writes a timing report to logs/search_<timestamp>.{log,json}
— see README.md "Reading the timing logs".
"""
import base64
import datetime as dt
import json
import logging
import os
import sys
import time
import traceback

import cv2
import webview

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline
from timing import Stopwatch

APP_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(APP_DIR, "web")
INDEX_HTML = os.path.join(WEB_DIR, "index.html")
LOG_DIR = os.path.join(APP_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

# --------------------------------------------------------------------------
# logging: console (visible when run from a terminal) + a persistent
# logs/app.log, plus a dedicated logs/search_<timestamp>.{log,json} report
# per search (written in run_search) so a run's timing can be reviewed
# after the fact without needing the console scrollback.
# --------------------------------------------------------------------------
logger = logging.getLogger("simsearch")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(os.path.join(LOG_DIR, "app.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)


def _thumb_b64(path, max_dim=220, sw=None):
    sw = sw if sw is not None else pipeline.sw_or_noop(None)
    with sw.measure("thumbnail", detail=os.path.basename(path)):
        img = pipeline.load_image_rgb(path, max_dim=max_dim)
        if img is None:
            return None
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


class Api:
    def __init__(self):
        self.window = None

    def set_window(self, window):
        self.window = window

    # ---- file/folder pickers -------------------------------------------
    def pick_image(self):
        result = self.window.create_file_dialog(
            webview.OPEN_DIALOG,
            allow_multiple=False,
            file_types=(
                "Images (*.jpg;*.jpeg;*.png;*.bmp;*.webp;*.tif;*.tiff)",
                "All files (*.*)",
            ),
        )
        if not result:
            return None
        path = result[0]
        return {"path": path, "thumb": _thumb_b64(path, 360)}

    def pick_folder(self):
        result = self.window.create_file_dialog(webview.FOLDER_DIALOG)
        if not result:
            return None
        return result[0]

    # ---- search -----------------------------------------------------------
    def run_search(self, query_path, folder_path, options=None):
        options = options or {}
        top_k = int(options.get("topK", 40))
        verify_all = bool(options.get("verifyAll", False))
        recursive = bool(options.get("recursive", True))
        gabor_weight = float(options.get("gaborWeight", 0.4))
        gram_weight = float(options.get("gramWeight", 0.6))
        use_cache = bool(options.get("useCache", True))

        run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        sw = Stopwatch(label=run_id)
        wall_t0 = time.perf_counter()
        stage_times = {}  # headline phase -> seconds (logged as it completes)

        def stage(name, t0):
            dur = time.perf_counter() - t0
            stage_times[name] = dur
            logger.info(f"[{run_id}] {name}: {dur * 1000:.0f} ms")
            return time.perf_counter()

        logger.info(f"[{run_id}] search start — query={os.path.basename(query_path)!r} "
                    f"folder={folder_path!r} recursive={recursive} verifyAll={verify_all} topK={top_k}")

        try:
            if not query_path or not os.path.isfile(query_path):
                return {"error": "Query image not found."}
            if not folder_path or not os.path.isdir(folder_path):
                return {"error": "Search folder not found."}

            t = time.perf_counter()
            query_desc = pipeline.compute_descriptor(query_path, max_dim=800, sw=sw)
            t = stage("query descriptor", t)
            if query_desc is None:
                return {"error": f"Could not read query image: {query_path}"}

            def index_progress(i, total, path):
                if self.window:
                    self.window.evaluate_js(
                        f"window.onIndexProgress && window.onIndexProgress({i},{total})"
                    )

            index = pipeline.build_index(
                folder_path, progress_cb=index_progress, recursive=recursive,
                use_cache=use_cache, sw=sw,
            )
            t = stage(f"index build ({len(index)} images)", t)

            scored = []
            query_abs = os.path.normcase(os.path.abspath(query_path))
            for path, desc in index.items():
                if os.path.normcase(os.path.abspath(path)) == query_abs:
                    continue
                score, gscore, mscore = pipeline.combined_score(
                    query_desc, desc, gabor_weight, gram_weight, sw=sw
                )
                scored.append((score, gscore, mscore, path))
            scored.sort(key=lambda x: -x[0])
            t = stage(f"stage-1 scoring ({len(scored)} candidates)", t)

            results = []
            for score, gscore, mscore, path in scored:
                results.append(
                    {
                        "path": path,
                        "name": os.path.basename(path),
                        "score": round(score, 4),
                        "gaborScore": round(gscore, 4),
                        "gramScore": round(mscore, 4),
                        "thumb": _thumb_b64(path, 220, sw=sw),
                        "verified": None,
                    }
                )
            t = stage(f"thumbnails ({len(results)} images)", t)

            # Stage-1 ranking is a fuzzy pre-filter (texture style, not exact geometry) —
            # a real embedded crop can legitimately sit outside a small top-K if it was
            # photographed/cropped at an unusual scale. Verifying everything is cheap
            # enough for small-to-medium folders, so do that unless the folder is large
            # or the caller explicitly asked for a bounded top-K.
            verify_n = len(results) if (verify_all or len(results) <= 80) else min(top_k, len(results))
            for i in range(verify_n):
                if self.window:
                    self.window.evaluate_js(
                        f"window.onVerifyProgress && window.onVerifyProgress({i + 1},{verify_n})"
                    )
                results[i]["verified"] = pipeline.verify_embedding(query_path, results[i]["path"], sw=sw)
            t = stage(f"stage-2 verification ({verify_n} candidates)", t)

            def sort_key(item):
                v = item["verified"]
                embedded = 1 if (v and v.get("matched")) else 0
                return (embedded, item["score"])

            results.sort(key=sort_key, reverse=True)

            wall_total = time.perf_counter() - wall_t0
            timing_rows = sw.summary()
            logger.info(f"[{run_id}] TOTAL: {wall_total * 1000:.0f} ms "
                        f"({len(index)} images, {verify_n} verified, "
                        f"{wall_total / max(len(index), 1) * 1000:.1f} ms/image indexed)")
            logger.info("\n" + sw.as_text(wall_total=wall_total))

            report = {
                "run_id": run_id,
                "query_path": query_path,
                "folder_path": folder_path,
                "options": options,
                "image_count": len(index),
                "verified_count": verify_n,
                "wall_total_ms": round(wall_total * 1000, 1),
                "stage_times_ms": {k: round(v * 1000, 1) for k, v in stage_times.items()},
                "timing_breakdown": timing_rows,
            }
            self._write_report(run_id, report)

            return {
                "query": {"path": query_path, "thumb": _thumb_b64(query_path, 360)},
                "count": len(results),
                "verifiedCount": sum(1 for r in results if r["verified"] and r["verified"].get("matched")),
                "results": results,
                "timing": {
                    "runId": run_id,
                    "wallTotalMs": round(wall_total * 1000, 1),
                    "stages": [{"name": k, "ms": round(v * 1000, 1)} for k, v in stage_times.items()],
                    "breakdown": timing_rows,
                    "reportFile": os.path.join(LOG_DIR, f"search_{run_id}.json"),
                },
            }
        except Exception as e:  # noqa: BLE001
            logger.exception(f"[{run_id}] search failed")
            return {"error": str(e)}

    @staticmethod
    def _write_report(run_id, report):
        try:
            with open(os.path.join(LOG_DIR, f"search_{run_id}.json"), "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        except Exception:
            logger.exception(f"[{run_id}] failed writing json report")

    # ---- misc ---------------------------------------------------------
    def open_in_explorer(self, path):
        try:
            if path and os.path.exists(path):
                os.startfile(os.path.dirname(path))  # noqa: S606
        except Exception:
            traceback.print_exc()
        return True

    def get_full_thumb(self, path, max_dim=1400):
        return _thumb_b64(path, max_dim)


def main():
    logger.info("=" * 70)
    logger.info("Tile Design Similarity Search starting")
    api = Api()
    window = webview.create_window(
        "Tile Design Similarity Search",
        INDEX_HTML,
        js_api=api,
        width=1360,
        height=880,
        min_size=(1080, 700),
        background_color="#e7e5df",
    )
    api.set_window(window)
    webview.start()


if __name__ == "__main__":
    main()
