from __future__ import annotations

from datetime import datetime
from io import BytesIO
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
import torch
import clip

from fruit_data import FRUITS
from diet_planner import render_diet_planner

st.set_page_config(page_title="FruitLens AI | Fruit Intelligence", page_icon="🍎", layout="wide")

CLASSES = list(FRUITS)
LOW_CONF = 0.30  # CLIP probability below this is flagged for a quick human check
NUTR = {"calories": "Calories (kcal)", "protein": "Protein (g)", "carbs": "Carbs (g)", "sugar": "Sugar (g)",
        "fat": "Fat (g)", "fibre": "Fibre (g)", "vitamin_c": "Vitamin C (mg)"}
MACROS = ["protein", "carbs", "fat", "fibre"]
WEIGHT_MODES = ["Typical piece weight", "100 g per fruit"]
MIN_CONF = 0.15  # below this the AI is too unsure: detection is shown greyed-out and excluded until the user ticks it
# Everyday fruits get full weight; rare look-alikes (physalis, nectarine...) are down-weighted so they stop stealing guesses.
COMMON = {"apple", "banana", "orange", "mango", "grapes", "watermelon", "strawberry", "pineapple", "papaya", "pear", "peach",
          "plum", "cherry", "kiwi", "pomegranate", "guava", "coconut", "lemon", "lime", "avocado", "blueberry", "raspberry",
          "blackberry", "dragon fruit", "lychee", "fig", "date", "apricot", "grapefruit", "tangerine", "passion fruit"}
PRIOR_RARE = 0.15
DV = {"calories": 2000, "protein": 50, "carbs": 275, "sugar": 50, "fat": 78, "fibre": 28, "vitamin_c": 90}
LOGO = ('<svg width="34" height="34" viewBox="0 0 40 40"><circle cx="20" cy="20" r="18" fill="none" stroke="#7fd1a7" stroke-width="3"/>'
        '<path d="M20 29c-6-2-9-8-5-14 6 0 10 3 10 8 0 3-2 5-5 6z" fill="#7fd1a7"/><circle cx="20" cy="20" r="3" fill="#fff"/></svg>')


def nutrition_label(t):
    rows = [("Total Fat", "fat", "g"), ("Total Carbohydrate", "carbs", "g"), ("Dietary Fibre", "fibre", "g"),
            ("Total Sugars", "sugar", "g"), ("Protein", "protein", "g"), ("Vitamin C", "vitamin_c", "mg")]
    html = ('<div class="nf"><div class="nf-title">Nutrition Facts</div><div class="nf-sub">Estimated total for all included fruit</div>'
            f'<div class="nf-cal"><span>Calories</span><span>{t["calories"]:.0f}</span></div><div class="nf-dv">% Daily Value*</div>')
    for label, k, unit in rows:
        html += f'<div class="nf-row"><span><b>{label}</b> {t[k]:.1f}{unit}</span><b>{t[k] / DV[k] * 100:.0f}%</b></div>'
    return html + '<div class="nf-foot">*Based on a 2,000 kcal diet. Approximate estimate, not dietary advice.</div></div>'

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html,body,.stApp,[class*="css"]{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif}
.stApp{background:#f4f7f5;color:#1f2f2c}
[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:1.4rem;max-width:1380px}
[data-testid="stSidebar"]{background:#0f221d;border-right:none}
[data-testid="stSidebar"] *{color:#d5e6de!important}
.brand{display:flex;align-items:center;gap:10px;margin:4px 0 2px}
.brand span{font-size:1.45rem;font-weight:800;color:#fff!important;letter-spacing:-.02em}
h1,h2,h3,h4{color:#1b3a32!important;letter-spacing:-.02em;font-weight:750}
[data-testid="stMetric"]{background:#fff;border:1px solid #e1ebe5;border-left:4px solid #3f9b73;padding:12px 16px;border-radius:12px;box-shadow:0 1px 3px rgba(20,60,45,.06)}
[data-testid="stMetricLabel"]{color:#6b7f77!important}
[data-testid="stMetricValue"]{color:#17372e!important;font-weight:700}
[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border-radius:16px;border-color:#e1ebe5!important;box-shadow:0 2px 8px rgba(20,60,45,.05)}
[data-testid="stFileUploader"]{background:#fff;border:2px dashed #9cc7b1;border-radius:16px;padding:12px}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primary"]{background:linear-gradient(135deg,#2f8f67,#3fae80);border:none;color:#fff;border-radius:10px;font-weight:650;min-height:2.8rem}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:600}
.stTabs [data-baseweb="tab-list"]{gap:6px}
.stTabs [data-baseweb="tab"]{background:#e7efea;border-radius:10px 10px 0 0;padding:8px 16px;font-weight:600}
.stTabs [aria-selected="true"]{background:#fff;color:#1f7a55!important}
.hero{background:linear-gradient(125deg,#0f221d 0%,#1d4a3c 60%,#2d7a5c 100%);border-radius:22px;padding:34px 38px;margin-bottom:22px;box-shadow:0 8px 24px rgba(15,34,29,.18)}
.hero .eyebrow{color:#8fe0b8;font-size:.74rem;font-weight:800;letter-spacing:.18em}
.hero h1{color:#fff!important;font-size:2.5rem;font-weight:800;margin:.5rem 0 .4rem}
.hero p{color:#c9e3d6;max-width:680px;margin:0 0 16px;font-size:1.02rem;line-height:1.55}
.chips span{display:inline-block;background:rgba(255,255,255,.12);color:#e6f6ee;border:1px solid rgba(255,255,255,.2);padding:5px 12px;border-radius:999px;font-size:.78rem;font-weight:600;margin:0 8px 6px 0}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:6px}
.step{background:#fff;border:1px solid #e1ebe5;border-radius:16px;padding:20px 22px;box-shadow:0 2px 8px rgba(20,60,45,.05)}
.step b{display:inline-flex;width:30px;height:30px;border-radius:50%;background:#e4f3ec;color:#237a55;align-items:center;justify-content:center;font-size:.9rem}
.step h4{margin:.7rem 0 .3rem;font-size:1.05rem}.step p{color:#62766e;font-size:.9rem;margin:0;line-height:1.5}
.nf{background:#fff;border:2px solid #14201c;border-radius:6px;padding:12px 16px;max-width:330px;font-family:Arial,Helvetica,sans-serif;color:#111}
.nf-title{font-size:1.9rem;font-weight:900;border-bottom:1px solid #111;line-height:1.1}
.nf-sub{font-size:.78rem;border-bottom:8px solid #111;padding:4px 0 6px}
.nf-cal{display:flex;justify-content:space-between;font-size:1.7rem;font-weight:900;border-bottom:4px solid #111;padding:6px 0}
.nf-dv{text-align:right;font-size:.78rem;font-weight:700;border-bottom:1px solid #111;padding:3px 0}
.nf-row{display:flex;justify-content:space-between;border-bottom:1px solid #999;padding:4px 0;font-size:.95rem}
.nf-foot{font-size:.72rem;padding-top:6px;color:#444}
.panel{background:#fff;border:1px solid #e1ebe5;border-radius:16px;padding:16px 20px}
.muted{color:#6b7d76;font-size:.88rem}
footer{visibility:hidden}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading FruitLens detection model…")
def load_model():
    # YOLO-World is used only to find boxes. The fruit names help it find fruit reliably
    # (a lone generic "fruit" prompt missed mangoes), but its labels are IGNORED: CLIP names each box.
    model = YOLO("yolov8s-worldv2.pt")
    model.set_classes(CLASSES + ["fruit"])
    return model


@st.cache_resource(show_spinner="Loading fruit image verifier…")
def load_clip_verifier():
    """Load CLIP once and build one text embedding per supported fruit."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device, jit=False)
    model.eval()
    templates = [
        "a photo of a {}, a type of fruit",
        "a close-up photo of a {}",
        "a photo of fresh {} fruit",
        "a photo of a {} cut in half",
    ]
    features = []
    with torch.no_grad():
        for fruit in CLASSES:
            tokens = clip.tokenize([t.format(fruit) for t in templates]).to(device)
            encoded = model.encode_text(tokens)
            encoded = encoded / encoded.norm(dim=-1, keepdim=True)
            mean_feature = encoded.mean(dim=0)
            mean_feature = mean_feature / mean_feature.norm()
            features.append(mean_feature)
    return model, preprocess, torch.stack(features), device


@st.cache_resource
def load_trained_classifier():
    """Optional fruit_classifier.npz from training/train_classifier.py (far more accurate than zero-shot)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fruit_classifier.npz")
    if not os.path.exists(path):
        return None
    d = np.load(path, allow_pickle=False)
    names = [str(c) for c in d["classes"]]
    if not all(n in FRUITS for n in names):
        return None
    return {"classes": names, "W": d["W"].astype("float32"), "b": d["b"].astype("float32")}


def verify_crop(crop, hint=None):
    """Classify one crop among all supported fruits with CLIP.

    Returns (fruit, probability, margin over 2nd guess, top-3 text). The probability is a
    softmax over the supported fruits, so it is a relative score, not a guarantee.
    """
    model, preprocess, text_features, device = load_clip_verifier()
    side = max(crop.size)  # pad to a square so CLIP sees the whole fruit instead of a centre-cropped slice
    square = Image.new("RGB", (side, side), (255, 255, 255))
    square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    tensor = preprocess(square).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = model.encode_image(tensor)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        trained = load_trained_classifier()
        if trained is not None:
            logits = feats.float().cpu().numpy()[0] @ trained["W"].T + trained["b"]
            e = np.exp(logits - logits.max())
            p_all = e / e.sum()
            order = np.argsort(-p_all)[:3]
            names = trained["classes"]
            top3 = ", ".join(f"{names[i].title()} {p_all[i]:.0%}" for i in order)
            return names[order[0]], float(p_all[order[0]]), float(p_all[order[0]] - p_all[order[1]]), top3
        probs = (100.0 * feats @ text_features.T).softmax(dim=-1).squeeze(0)
        prior = torch.tensor([1.0 if c in COMMON else PRIOR_RARE for c in CLASSES], device=probs.device).to(probs.dtype)
        if hint in CLASSES:
            prior[CLASSES.index(hint)] *= 1.5
        probs = probs * prior
        probs = probs / probs.sum()
        top = torch.topk(probs, 3)
    idx = [int(i) for i in top.indices]
    p = [float(v) for v in top.values]
    top3 = ", ".join(f"{CLASSES[i].title()} {v:.0%}" for i, v in zip(idx, p))
    return CLASSES[idx[0]], p[0], p[0] - p[1], top3


def _box_iou(a, b):
    """Intersection-over-union for xyxy boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / max(area_a + area_b - inter, 1)


def _intersection_over_smaller(a, b):
    """Overlap relative to the smaller box; useful for nested duplicate boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / max(min(area_a, area_b), 1)


def remove_duplicate_boxes(candidates, threshold=0.58, containment_threshold=0.88):
    """Suppress same-object boxes across labels without merging nearby fruit.

    IoU catches similarly-sized duplicates; containment catches a tight box
    nested inside a much larger box for the same physical fruit.
    """
    kept = []
    for item in sorted(candidates, key=lambda x: x["confidence"], reverse=True):
        duplicate = False
        for prev in kept:
            a, b = item["box"], prev["box"]
            if (_box_iou(a, b) >= threshold or
                    _intersection_over_smaller(a, b) >= containment_threshold):
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return kept


def _tiles(w, h, n=2, overlap=0.25):
    tw, th = int(w / n * (1 + overlap)), int(h / n * (1 + overlap))
    xs = [round(i * (w - tw) / (n - 1)) for i in range(n)]
    ys = [round(i * (h - th) / (n - 1)) for i in range(n)]
    return tw, th, [(x, y) for y in ys for x in xs]


def analyze_image(image, conf, iou, max_det, thorough=True):
    detector = load_model()
    W, H = image.size

    def run(img, threshold):
        res = detector(img, conf=threshold, iou=iou, max_det=max_det, agnostic_nms=True, verbose=False)[0]
        return [([int(v) for v in b.xyxy[0].tolist()], float(b.conf[0]), str(detector.names[int(b.cls[0])]).lower())
                for b in (res.boxes if res.boxes is not None else [])]

    def propose(threshold):
        found = [{"box": b, "confidence": c, "hint": h} for b, c, h in run(image, threshold)]
        if thorough:  # also scan 4 overlapping tiles (like zooming in) to catch smaller / hidden fruit
            tw, th, origins = _tiles(W, H)
            for ox, oy in origins:
                for (bx1, by1, bx2, by2), c, h in run(image.crop((ox, oy, ox + tw, oy + th)), threshold):
                    cut = ((bx1 <= 3 and ox > 0) or (by1 <= 3 and oy > 0) or
                           (bx2 >= tw - 3 and ox + tw < W) or (by2 >= th - 3 and oy + th < H))
                    if not cut:  # skip boxes sliced by an inner tile edge
                        found.append({"box": [bx1 + ox, by1 + oy, bx2 + ox, by2 + oy], "confidence": c, "hint": h})
        return remove_duplicate_boxes(found, 0.5, 0.82)

    candidates = propose(conf)
    if not candidates and conf > 0.03:
        candidates = propose(0.03)
    whole_image = False
    if not candidates:
        candidates, whole_image = [{"box": [0, 0, W, H], "confidence": 0.0}], True

    dets, annotated = [], image.copy()
    draw = ImageDraw.Draw(annotated)
    for item in candidates:
        x1, y1, x2, y2 = item["box"]
        crop = image.crop((max(0, x1), max(0, y1), min(W, x2), min(H, y2)))
        if crop.width < 8 or crop.height < 8:
            continue
        name, prob, margin, top3 = verify_crop(crop, item.get("hint"))
        accepted = whole_image or prob >= MIN_CONF
        low = prob < LOW_CONF or whole_image
        status = ("Low confidence - whole-image guess" if whole_image else "Low confidence - excluded" if not accepted
                  else "Low confidence - please check" if low else "Confident")
        dets.append({"fruit": name, "confidence": item["confidence"], "detector_fruit": "box", "clip_fruit": name,
                     "verification_score": prob, "verification_margin": margin, "top3": top3,
                     "status": status, "accepted": accepted, "box": item["box"]})
    dets.sort(key=lambda d: d["verification_score"], reverse=True)
    merged = []
    for d in dets:  # same fruit + heavy overlap = the same physical fruit seen twice
        if not any(d["fruit"] == k["fruit"] and (_box_iou(d["box"], k["box"]) >= 0.35 or
                   _intersection_over_smaller(d["box"], k["box"]) >= 0.7) for k in merged):
            merged.append(d)
    dets = merged
    if dets and not any(d["accepted"] for d in dets):  # never end up with an empty result
        for d in dets:
            d["accepted"], d["status"] = True, "Low confidence - please check"
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        outline = "#8a9290" if not d["accepted"] else "#c47a19" if d["status"].startswith("Low") else "#167a55"
        draw.rectangle((x1, y1, x2, y2), outline=outline, width=max(3, W // 350))
    return annotated, dets


def group(dets):
    g = {}
    for d in dets:
        g.setdefault(d["fruit"], []).append(d["confidence"])
    return g


def weight_of(fruit, mode):
    return FRUITS[fruit]["piece_g"] if mode == WEIGHT_MODES[0] else 100.0


def per_item(fruit, mode):
    """Nutrition of ONE detected fruit (None = unknown)."""
    f, w = FRUITS[fruit], weight_of(fruit, mode)
    return {k: (None if f[k] is None else f[k] * w / 100) for k in NUTR}


def totals_for(groups, mode):
    t = {k: 0.0 for k in NUTR}
    for fruit, scores in groups.items():
        for k, v in per_item(fruit, mode).items():
            t[k] += (v or 0) * len(scores)
    return t


def fmt(v, key):
    if v is None:
        return "—"
    return f"{v:.0f} kcal" if key == "calories" else (f"{v:.0f} mg" if key == "vitamin_c" else f"{v:.1f} g")


def render_result(rec, mode):
    dets = rec["detections"]
    if not dets:
        st.warning("No supported fruit detected. Try a clearer image or lower the confidence threshold.")
        st.image(rec["annotated"], use_container_width=True)
        return

    # Human-in-the-loop review: model output is a suggestion, not ground truth.
    with st.expander("Review and correct detected fruits", expanded=any(
            str(d.get("status", "")).startswith("Low") for d in dets)):
        st.caption("Check each label against the photo. Correct the fruit name if needed. Only checked detections are included in nutrition totals.")
        with st.form(f"fruit_review_{rec['timestamp']}_{rec['filename']}"):
            edits = []
            for i, d in enumerate(dets):
                c1, c2, c3 = st.columns([2, 2, 1])
                c1.markdown(f"**Detection {i+1}**")
                c1.caption(f"AI top guesses: {d.get('top3', '')} · box score {d['confidence']:.0%}")
                default_name = d.get("corrected_fruit", d["fruit"])
                selected = c2.selectbox(
                    "Fruit label", CLASSES,
                    index=CLASSES.index(default_name) if default_name in CLASSES else 0,
                    format_func=lambda x: x.title(),
                    key=f"fruit_label_{rec['timestamp']}_{rec['filename']}_{i}",
                    label_visibility="collapsed",
                )
                default_accept = d.get("accepted", d.get("status") != "Needs review")
                accepted = c3.checkbox(
                    "Include", value=default_accept,
                    key=f"fruit_accept_{rec['timestamp']}_{rec['filename']}_{i}",
                )
                edits.append((selected, accepted))
            submitted = st.form_submit_button("Apply reviewed labels", type="primary")
            if submitted:
                for d, (selected, accepted) in zip(dets, edits):
                    d["corrected_fruit"] = selected
                    d["fruit"] = selected
                    d["accepted"] = accepted
                    d["status"] = "Accepted after manual review" if accepted else "Excluded"
                st.success("Review applied. Nutrition totals below use only included detections.")

    # Redraw boxes using the corrected labels and inclusion state.
    annotated = rec["source"].copy() if "source" in rec else rec["annotated"].copy()
    draw = ImageDraw.Draw(annotated)
    fsize = max(14, annotated.width // 45)
    try:
        font = ImageFont.load_default(size=fsize)
    except Exception:
        font = None
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        accepted = d.get("accepted", d.get("status") != "Needs review")
        if not accepted:
            continue
        fruit_label = d.get("corrected_fruit", d["fruit"]).title()
        label = (f"{fruit_label} {d.get('verification_score', 0):.0%}" if d.get("verification_score") is not None else fruit_label) if accepted else f"Excluded: {fruit_label}"
        color = "#8a9290" if not accepted else "#c47a19" if str(d.get("status", "")).startswith("Low") else "#167a55"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=max(3, annotated.width // 350))
        text_y = max(0, y1 - fsize - 6)
        try:
            bounds = draw.textbbox((x1, text_y), label, font=font)
            draw.rectangle(bounds, fill=color)
        except Exception:
            pass
        draw.text((x1, text_y), label, fill="white", font=font)

    accepted_dets = [d for d in dets if d.get("accepted", d.get("status") != "Needs review")]
    excluded_dets = [d for d in dets if not d.get("accepted", d.get("status") != "Needs review")]
    left, right = st.columns([1.1, 1])
    left.image(annotated, use_container_width=True)
    groups = group(accepted_dets)
    totals = totals_for(groups, mode)
    with right:
        st.markdown(f"#### {len(accepted_dets)} included · {len(excluded_dets)} excluded · {len(groups)} fruit type(s)")
        st.caption("Review labels above before using nutrition estimates. Model predictions are suggestions, not guaranteed identifications.")
        if excluded_dets:
            st.info(f"{len(excluded_dets)} detection(s) were too uncertain and are left out of the totals and the image. Open the review panel above to include any of them.")
        if not groups:
            st.info("No detections passed the cross-check. Review the 'Every detection' tab before using any nutrition estimate.")
        c = st.columns(2)
        c[0].metric("Total calories", fmt(totals["calories"], "calories"))
        c[1].metric("Total protein", fmt(totals["protein"], "protein"))
        c = st.columns(2)
        c[0].metric("Total carbs", fmt(totals["carbs"], "carbs"))
        c[1].metric("Total fibre", fmt(totals["fibre"], "fibre"))

    t1, t2, t3 = st.tabs(["🍎 Individual fruits", "📊 Total nutrition", "🔎 Every detection"])

    with t1:
        st.caption("Nutrition of ONE piece of each detected fruit, plus the subtotal for all pieces of that type.")
        for fruit, scores in sorted(groups.items()):
            info, w, one = FRUITS[fruit], weight_of(fruit, mode), per_item(fruit, mode)
            n = len(scores)
            with st.container(border=True):
                h1, h2 = st.columns([2, 5])
                h1.markdown(f"### {info['emoji']} {fruit.title()}")
                h1.caption(f"{info['category']} · {n} detected · {sum(scores)/n:.0%} avg detector confidence · {w:g} g each")
                cols = h2.columns(6)
                for col, k in zip(cols, ["calories", "protein", "carbs", "sugar", "fat", "fibre"]):
                    col.metric(NUTR[k].split(" (")[0], fmt(one[k], k))
                sub = {k: (None if one[k] is None else one[k] * n) for k in NUTR}
                st.caption(f"Per piece above. All {n} together: {fmt(sub['calories'], 'calories')} · protein "
                           f"{fmt(sub['protein'], 'protein')} · carbs {fmt(sub['carbs'], 'carbs')} · "
                           f"vitamin C {fmt(sub['vitamin_c'], 'vitamin_c')}")

    with t2:
        lab_col, met_col = st.columns([1, 2])
        lab_col.markdown(nutrition_label(totals), unsafe_allow_html=True)
        with met_col:
            row1 = st.columns(2)
            for col, k in zip(row1, ["calories", "protein"]):
                col.metric(NUTR[k], f"{totals[k]:.1f}")
            row2 = st.columns(2)
            for col, k in zip(row2, ["carbs", "sugar"]):
                col.metric(NUTR[k], f"{totals[k]:.1f}")
            row3 = st.columns(3)
            for col, k in zip(row3, ["fat", "fibre", "vitamin_c"]):
                col.metric(NUTR[k], f"{totals[k]:.1f}")
        sub_rows, macro_rows, cal_rows = [], [], []
        for fruit, scores in sorted(groups.items()):
            one, n = per_item(fruit, mode), len(scores)
            row = {"Fruit": fruit.title(), "Count": n, "Weight each (g)": weight_of(fruit, mode)}
            row.update({NUTR[k]: round((one[k] or 0) * n, 1) for k in NUTR})
            sub_rows.append(row)
            cal_rows.append({"Fruit": fruit.title(), "Calories": (one["calories"] or 0) * n})
            for k in MACROS:
                macro_rows.append({"Fruit": fruit.title(), "Nutrient": k.title(), "Grams": (one[k] or 0) * n})
        if macro_rows:
            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**Macronutrients by fruit (g)**")
                st.altair_chart(alt.Chart(pd.DataFrame(macro_rows)).mark_bar().encode(
                    x=alt.X("Fruit:N", title=None), y=alt.Y("Grams:Q"), color="Nutrient:N",
                    tooltip=["Fruit", "Nutrient", alt.Tooltip("Grams:Q", format=".1f")]), use_container_width=True)
            with g2:
                st.markdown("**Share of total calories**")
                st.altair_chart(alt.Chart(pd.DataFrame(cal_rows)).mark_arc(innerRadius=55).encode(
                    theta="Calories:Q", color="Fruit:N",
                    tooltip=["Fruit", alt.Tooltip("Calories:Q", format=".0f")]), use_container_width=True)
        else:
            st.info("Nutrition charts are unavailable until at least one fruit is confirmed.")
        table = pd.DataFrame(sub_rows)
        total_row = {"Fruit": "TOTAL", "Count": len(accepted_dets), "Weight each (g)": None}
        total_row.update({NUTR[k]: round(totals[k], 1) for k in NUTR})
        st.dataframe(pd.concat([table, pd.DataFrame([total_row])]), use_container_width=True, hide_index=True)

    with t3:
        rows = []
        for i, d in enumerate(dets, 1):
            included = d.get("accepted", d.get("status") != "Needs review")
            display_fruit = d.get("corrected_fruit", d["fruit"])
            one = per_item(display_fruit, mode) if included else {k: None for k in NUTR}
            rows.append({"#": i, "Fruit": display_fruit.title(),
                         "AI identification": (d.get("clip_fruit") or "Unavailable").title(),
                         "Review status": "Included" if included else "Excluded",
                         "Detector confidence (%)": round(d["confidence"] * 100, 1),
                         "AI confidence": (None if d.get("verification_score") is None else round(d["verification_score"], 3)),
                         "Margin over 2nd guess": (None if d.get("verification_margin") is None else round(d["verification_margin"], 3)),
                         "Weight (g)": (None if not included else weight_of(display_fruit, mode)),
                         **{NUTR[k]: (None if one[k] is None else round(one[k], 1)) for k in NUTR}})
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download this table (CSV)", df.to_csv(index=False).encode(), f"{rec['filename']}_fruitlens.csv",
                           "text/csv", key=f"dl_{rec['timestamp']}_{rec['filename']}")


st.session_state.setdefault("history", [])
st.session_state.setdefault("latest", [])

with st.sidebar:
    st.markdown(f'<div class="brand">{LOGO}<span>FruitLens</span></div>', unsafe_allow_html=True)
    st.caption("FRUIT INTELLIGENCE PLATFORM")
    page = st.radio("WORKSPACE", ["Analyze fruits", "Smart Diet Planner", "Fruit library", "History", "About"])
    st.divider()
    mode = st.radio("Weight assumption", WEIGHT_MODES,
                    help="Typical piece weight uses an average size for each fruit. 100 g uses a flat 100 g per detected fruit.")
    st.divider()
    st.caption(f"YOLOv8s-World boxes + CLIP identification · **{len(CLASSES)} fruits** supported · build v7")
    st.caption("Trained classifier active" if load_trained_classifier() else "Using pretrained zero-shot classifier")

st.markdown('<div class="hero"><div class="eyebrow">AI FRUIT RECOGNITION · NUTRITION INSIGHTS</div><h1>Know your fruit. Instantly.</h1>'
            '<p>Upload a photo. FruitLens finds every fruit, identifies it, and builds a nutrition breakdown for each piece and for the whole plate.</p>'
            f'<div class="chips"><span>{len(CLASSES)} fruits</span><span>7 nutrients</span><span>Per-fruit + total</span><span>Human review built in</span></div></div>',
            unsafe_allow_html=True)

if page == "Smart Diet Planner":
    render_diet_planner()

elif page == "Analyze fruits":
    files = st.file_uploader("Choose fruit images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    with st.expander("Detection settings"):
        a, b, c = st.columns(3)
        conf = a.slider("Detection score threshold", 0.02, 0.90, 0.15, 0.01, help="Lower = finds more fruit (and a few false boxes). Crowded fruit bowls work best around 0.05-0.15.")
        iou = b.slider("IoU threshold", 0.10, 0.90, 0.50, 0.05)
        max_det = c.slider("Max detections / image", 10, 200, 100, 10)
        thorough = st.checkbox("Thorough scan (also zooms into 4 image tiles: finds more fruit, a bit slower)", value=True)
    if files:
        cols = st.columns(min(3, len(files)))
        for i, f in enumerate(files):
            cols[i % len(cols)].image(Image.open(BytesIO(f.getvalue())).convert("RGB"), caption=f.name, use_container_width=True)
        if st.button("Run AI analysis", type="primary", use_container_width=True):
            batch, bar = [], st.progress(0)
            for i, f in enumerate(files):
                try:
                    src = Image.open(BytesIO(f.getvalue())).convert("RGB")
                    ann, dets = analyze_image(src, conf, iou, max_det, thorough)
                    rec = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "filename": f.name,
                           "detections": dets, "annotated": ann, "source": src.copy()}
                    batch.append(rec)
                    st.session_state.history.append(rec)
                except Exception as exc:
                    st.error(f"Could not analyze {f.name}: {exc}")
                bar.progress((i + 1) / len(files))
            bar.empty()
            st.session_state.latest = batch
    elif not st.session_state.latest:
        st.markdown('<div class="steps"><div class="step"><b>1</b><h4>Upload a photo</h4><p>JPG or PNG with the fruit clearly visible. Batch upload is supported.</p></div>'
                '<div class="step"><b>2</b><h4>AI finds and names each fruit</h4><p>A detector locates every fruit, then a second model identifies each one and scores its confidence.</p></div>'
                '<div class="step"><b>3</b><h4>Review the nutrition</h4><p>See each fruit on its own, plus a full nutrition label for the whole plate. Correct any label with one click.</p></div></div>', unsafe_allow_html=True)
    for idx, rec in enumerate(st.session_state.latest, 1):
        st.divider()
        st.markdown(f"### {idx}. {rec['filename']}")
        render_result(rec, mode)
    if st.session_state.latest:
        st.caption("Values are approximate reference estimates, not dietary advice. Totals assume the weight option chosen in the sidebar.")

elif page == "Fruit library":
    st.subheader("Fruit library")
    q, cats = st.columns([2, 3])
    query = q.text_input("Search", placeholder="e.g. mango")
    cat_opts = sorted({v["category"] for v in FRUITS.values()})
    chosen = cats.multiselect("Category", cat_opts, default=cat_opts)
    rows = [{"Fruit": f"{v['emoji']} {k.title()}", "Category": v["category"], "Typical piece (g)": v["piece_g"],
             **{NUTR[n] + " /100g": v[n] for n in NUTR}}
            for k, v in FRUITS.items() if v["category"] in chosen and query.lower() in k]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.markdown("#### Compare fruits (per 100 g)")
    picks = st.multiselect("Pick up to 6 fruits", [k.title() for k in FRUITS], default=["Apple", "Banana", "Orange", "Mango"], max_selections=6)
    metric = st.selectbox("Nutrient", list(NUTR.values()))
    key = next(k for k, v in NUTR.items() if v == metric)
    comp = pd.DataFrame([{"Fruit": p, "Value": FRUITS[p.lower()][key] or 0} for p in picks])
    if not comp.empty:
        st.altair_chart(alt.Chart(comp).mark_bar().encode(x=alt.X("Fruit:N", sort="-y", title=None), y=alt.Y("Value:Q", title=metric),
                        tooltip=["Fruit", "Value"]), use_container_width=True)

elif page == "History":
    st.subheader("Session history")
    hist = st.session_state.history
    if hist:
        df = pd.DataFrame([{"Date & time": r["timestamp"], "Image": r["filename"], "Fruits detected": len(r["detections"]),
                            "Types": ", ".join(sorted({d["fruit"].title() for d in r["detections"]})) or "—"} for r in hist[::-1]])
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Export history (CSV)", df.to_csv(index=False).encode(), "fruitlens_history.csv", "text/csv")
        if st.button("Clear history"):
            st.session_state.history, st.session_state.latest = [], []
            st.rerun()
    else:
        st.info("No analyses yet. Run one in Analyze fruits.")

else:
    st.subheader("About FruitLens AI")
    st.markdown(f"""
**Models:** pretrained YOLOv8s-World finds fruit regions, then CLIP (ViT-B/32) identifies each region among the supported fruits. Its percentage is a relative score, not a guarantee, and low-confidence results are flagged for review. The app includes manual review so users can correct labels and exclude false detections. Rare look-alike fruits are down-weighted so everyday fruit is named more reliably. Fruit with very low confidence is greyed out and left out of totals until you tick it. Nutrition values are approximate and in line with published reference tables such as USDA FoodData Central, not laboratory-verified. These models have not been custom-trained on this project's labelled fruit dataset, so recognition is not guaranteed.

**Nutrition:** approximate reference values per 100 g, scaled by a typical piece weight (or 100 g, your choice). Only detections marked Include contribute to totals (all are included by default; you can untick or relabel any of them). The app cannot measure actual fruit weight, edible portion, or ripeness.

**Supported fruits:** {" · ".join(f"{v['emoji']} {k.title()}" for k, v in FRUITS.items())}
""")

st.markdown('<p style="text-align:center;color:#71819a;font-size:.8rem;">FRUITLENS AI · COMPUTER VISION + FRUIT NUTRITION · EDUCATIONAL PROJECT</p>', unsafe_allow_html=True)
