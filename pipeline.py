"""
pipeline.py — the similarity-search core.

Two-stage design (see the conversation this came out of):

  Stage 1 — candidate ranking (cheap, runs on every image in the folder)
      Gabor filter bank   -> "rose diagram": which directions the veins run
      Gram-matrix texture -> CNN (mobilenet_v2) feature-channel correlations,
                              a lighting/position-independent texture "style"
                              fingerprint (the classic Gatys et al. trick)
      combined by weighted cosine similarity into one ranking score.

  Stage 2 — geometric verification (expensive, runs on the top-K only)
      SIFT keypoints + RANSAC homography: proves (or disproves) that the
      query is *actually* the same crop of the candidate, scale/rotation
      invariant, and returns the bounding quad + an inlier-count confidence.

Both stages are exactly what we validated by hand on big_carpet.jpg /
small_blue.png before building this app.
"""
from __future__ import annotations

import os
import pickle
import traceback
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torchvision

from timing import sw_or_noop

# --------------------------------------------------------------------------
# model (lazy-loaded singleton — first call downloads ~14MB mobilenet_v2
# weights if not already cached by torch)
# --------------------------------------------------------------------------
_DEVICE = "cpu"
_LAYER_IDX = 4  # early-mid block: enough receptive field for texture, still local
_GABOR_ORIENTS = 8
_GABOR_FREQS = (0.08, 0.15, 0.25)

_model = None
_mean = None
_std = None
_sift = None


def _get_model():
    global _model, _mean, _std
    if _model is None:
        weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
        full = torchvision.models.mobilenet_v2(weights=weights).features.to(_DEVICE).eval()
        _model = torch.nn.Sequential(*list(full.children())[:_LAYER_IDX])
        _mean = torch.tensor(weights.transforms().mean).view(1, 3, 1, 1)
        _std = torch.tensor(weights.transforms().std).view(1, 3, 1, 1)
    return _model, _mean, _std


def _get_sift():
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.01, edgeThreshold=20)
    return _sift


# --------------------------------------------------------------------------
# image loading (np.fromfile + imdecode handles unicode/Windows paths that
# cv2.imread silently fails on)
# --------------------------------------------------------------------------
def load_image_rgb(path, max_dim=512, sw=None):
    sw = sw_or_noop(sw)
    with sw.measure("load_image", detail=os.path.basename(path)):
        try:
            data = np.fromfile(path, dtype=np.uint8)
            if data.size == 0:
                return None
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            return None
        if img is None:
            return None
        h, w = img.shape[:2]
        scale = max_dim / max(h, w)
        if scale < 1:
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------
# stage 1a — Gabor orientation rose
# --------------------------------------------------------------------------
def gabor_rose(img_rgb, sw=None):
    sw = sw_or_noop(sw)
    with sw.measure("gabor_rose"):
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        bg = cv2.GaussianBlur(gray, (0, 0), 15)
        detail = gray - bg
        energies = np.zeros(_GABOR_ORIENTS, dtype=np.float64)
        for oi in range(_GABOR_ORIENTS):
            theta = oi * np.pi / _GABOR_ORIENTS
            for freq in _GABOR_FREQS:
                kernel = cv2.getGaborKernel((21, 21), sigma=4.0, theta=theta,
                                             lambd=1.0 / freq, gamma=0.6, psi=0)
                resp = cv2.filter2D(detail, cv2.CV_32F, kernel)
                energies[oi] += float(np.mean(resp ** 2))
        s = energies.sum()
        if s > 0:
            energies /= s
        return energies


# --------------------------------------------------------------------------
# stage 1b — Gram-matrix texture-style descriptor
#
# The Gram matrix is NOT scale-invariant: the same physical texture fed to
# the CNN at a different pixel scale produces a measurably different
# channel-correlation signature (a tile photographed close-up vs a wide
# slab shot of the same material look different to a fixed-receptive-field
# conv net). Two designs that really are the same material can legitimately
# sit at different pixel scales (a 1024px slab photo vs a 180px swatch
# crop), so a single fixed-size descriptor under-ranks true matches.
#
# Fix: store the Gram matrix at a few canonical "zoom" levels per image
# (cheap — fixed cost per image, not per pair) and at comparison time take
# the best-aligned pair. This is what actually recovers a real embedded
# crop's rank in the results (verified against big_carpet.jpg /
# small_blue.png while building this).
# --------------------------------------------------------------------------
_GRAM_ZOOM_SCALES = (0.75, 1.0, 1.4)  # relative "how much of the image fills the CNN input"


@torch.no_grad()
def gram_descriptor(img_rgb, size=224, zoom_scales=_GRAM_ZOOM_SCALES, sw=None):
    sw = sw_or_noop(sw)
    model, mean, std = _get_model()
    h0, w0 = img_rgb.shape[:2]
    grams = []
    for zoom in zoom_scales:
        with sw.measure("gram_prep", detail=f"zoom={zoom}"):
            # resize so a `size/zoom`-px window of the source maps onto the CNN's `size` input:
            # zoom>1 = "zoomed in" (less of the source per CNN pixel), zoom<1 = "zoomed out"
            target_short = max(8, int(round(size / zoom)))
            scale = target_short / min(h0, w0)
            rh, rw = max(size, int(round(h0 * scale))), max(size, int(round(w0 * scale)))
            resized = cv2.resize(img_rgb, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            # center-crop to size x size
            y0 = (rh - size) // 2
            x0 = (rw - size) // 2
            crop = resized[y0:y0 + size, x0:x0 + size]
            t = torch.from_numpy(crop).float().permute(2, 0, 1).unsqueeze(0) / 255.0
            t = (t - mean) / std
        with sw.measure("gram_forward", detail=f"zoom={zoom}"):
            feat = model(t)
            b, c, h, w = feat.shape
            f = feat.reshape(c, h * w)
            g = (f @ f.t()) / (c * h * w)
            grams.append(g.flatten().numpy())
    return grams  # list, one per zoom level


def cos_sim(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float(np.dot(a, b) / denom)


@dataclass
class Descriptor:
    rose: np.ndarray
    gram: list  # list of Gram vectors, one per zoom level (see _GRAM_ZOOM_SCALES)


def compute_descriptor(path, max_dim=512, sw=None):
    sw = sw_or_noop(sw)
    with sw.measure("compute_descriptor", detail=os.path.basename(path)):
        img = load_image_rgb(path, max_dim=max_dim, sw=sw)
        if img is None:
            return None
        return Descriptor(rose=gabor_rose(img, sw=sw), gram=gram_descriptor(img, sw=sw))


def best_gram_sim(grams_a, grams_b):
    """Best-aligned similarity across all (zoom_a, zoom_b) pairs — makes the
    comparison robust to the two images being photographed/cropped at
    different physical scales of the same material."""
    best = -1.0
    for ga in grams_a:
        for gb in grams_b:
            s = cos_sim(ga, gb)
            if s > best:
                best = s
    return best


def combined_score(desc_a: Descriptor, desc_b: Descriptor, gabor_weight=0.4, gram_weight=0.6, sw=None):
    sw = sw_or_noop(sw)
    with sw.measure("score.combine"):
        gscore = cos_sim(desc_a.rose, desc_b.rose)
        mscore = best_gram_sim(desc_a.gram, desc_b.gram)
        return gabor_weight * gscore + gram_weight * mscore, gscore, mscore


# --------------------------------------------------------------------------
# stage 2 — SIFT + RANSAC geometric verification ("is it actually embedded")
# --------------------------------------------------------------------------
def verify_embedding(query_path, candidate_path, ratio=0.75, ransac_thresh=5.0, min_inliers=12, sw=None,
                      query_cache=None):
    """query_cache: optional dict the caller can reuse across many calls with
    the same query_path, so the query image isn't re-decoded and re-SIFT'd
    for every single candidate (see the timing breakdown for why this
    matters — it's the single biggest stage-2 cost when unset)."""
    sw = sw_or_noop(sw)
    sift = _get_sift()
    cand_name = os.path.basename(candidate_path)

    if query_cache is not None and query_cache.get("path") == query_path:
        qg, kp1, des1 = query_cache["qg"], query_cache["kp"], query_cache["des"]
    else:
        with sw.measure("verify.load_query", detail=cand_name):
            q = load_image_rgb(query_path, max_dim=800)
        if q is None:
            return {"matched": False, "reason": "decode-failed"}
        qg = cv2.cvtColor(q, cv2.COLOR_RGB2GRAY)
        with sw.measure("verify.sift_detect_query", detail=cand_name):
            kp1, des1 = sift.detectAndCompute(qg, None)
        if query_cache is not None:
            query_cache.update(path=query_path, qg=qg, kp=kp1, des=des1)

    with sw.measure("verify.load_candidate", detail=cand_name):
        c = load_image_rgb(candidate_path, max_dim=1600)
    if c is None or des1 is None or len(kp1) < 8:
        return {"matched": False, "reason": "decode-failed"}

    cg = cv2.cvtColor(c, cv2.COLOR_RGB2GRAY)
    with sw.measure("verify.sift_detect_candidate", detail=cand_name):
        kp2, des2 = sift.detectAndCompute(cg, None)
    if des2 is None or len(kp2) < 8:
        return {"matched": False, "reason": "too-few-keypoints"}

    with sw.measure("verify.match", detail=cand_name):
        bf = cv2.BFMatcher(cv2.NORM_L2)
        matches = bf.knnMatch(des1, des2, k=2)
        good = [m for m, n in matches if len(matches) and m.distance < ratio * n.distance]
    if len(good) < 4:
        return {"matched": False, "reason": "too-few-matches", "good_matches": len(good)}

    with sw.measure("verify.homography", detail=cand_name):
        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
    if H is None:
        return {"matched": False, "reason": "no-homography", "good_matches": len(good)}

    inliers = int(mask.sum())
    inlier_ratio = inliers / len(good)
    matched = inliers >= min_inliers and inlier_ratio >= 0.35

    result = {
        "matched": matched,
        "good_matches": len(good),
        "inliers": inliers,
        "inlier_ratio": round(inlier_ratio, 3),
    }
    if matched:
        h, w = qg.shape
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(corners, H)
        result["box"] = proj.reshape(-1, 2).tolist()
        result["candidate_size"] = [c.shape[1], c.shape[0]]
        sx = float(np.hypot(H[0, 0], H[1, 0]))
        sy = float(np.hypot(H[0, 1], H[1, 1]))
        result["scale"] = round((sx + sy) / 2, 3)
    return result


# --------------------------------------------------------------------------
# folder indexing (with an on-disk cache so repeat searches are fast)
# --------------------------------------------------------------------------
SUPPORTED_EXT = {".jpg", ".jpeg", ".png"}
CACHE_FILENAME = ".simsearch_cache.pkl"


def iter_images(folder, recursive=True):
    if recursive:
        for root, _dirs, files in os.walk(folder):
            for fn in files:
                if os.path.splitext(fn)[1].lower() in SUPPORTED_EXT:
                    yield os.path.join(root, fn)
    else:
        for fn in os.listdir(folder):
            p = os.path.join(folder, fn)
            if os.path.isfile(p) and os.path.splitext(fn)[1].lower() in SUPPORTED_EXT:
                yield p


def _cache_path(folder):
    return os.path.join(folder, CACHE_FILENAME)


def build_index(folder, progress_cb=None, recursive=True, use_cache=True, max_dim=512, sw=None):
    """Returns {path: Descriptor}. Caches descriptors to a sidecar pickle
    file in `folder`, keyed by (path, mtime, size) so unchanged files are
    never recomputed."""
    sw = sw_or_noop(sw)
    cache = {}
    cpath = _cache_path(folder)
    if use_cache and os.path.exists(cpath):
        with sw.measure("index.cache_load"):
            try:
                with open(cpath, "rb") as f:
                    cache = pickle.load(f)
            except Exception:
                cache = {}

    with sw.measure("index.scan_folder"):
        paths = list(iter_images(folder, recursive=recursive))
    total = len(paths)
    index = {}
    changed = False

    for i, p in enumerate(paths):
        with sw.measure("index.stat", detail=os.path.basename(p)):
            try:
                st = os.stat(p)
                key = (p, st.st_mtime, st.st_size)
            except OSError:
                continue
        cached = cache.get(p)
        if cached and cached.get("key") == key:
            with sw.measure("index.cache_hit", detail=os.path.basename(p)):
                index[p] = Descriptor(rose=cached["rose"], gram=cached["gram"])
        else:
            try:
                desc = compute_descriptor(p, max_dim=max_dim, sw=sw)
            except Exception:
                traceback.print_exc()
                desc = None
            if desc is not None:
                index[p] = desc
                cache[p] = {"key": key, "rose": desc.rose, "gram": desc.gram}
                changed = True
        if progress_cb:
            progress_cb(i + 1, total, p)

    if use_cache and changed:
        with sw.measure("index.cache_save"):
            try:
                with open(cpath, "wb") as f:
                    pickle.dump(cache, f)
            except Exception:
                pass

    return index
