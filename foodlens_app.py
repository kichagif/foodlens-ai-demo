from __future__ import annotations

from datetime import datetime
from io import BytesIO

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
import torch
import clip

from fruit_data import FRUITS

st.set_page_config(page_title="FruitLens AI | Fruit Intelligence", page_icon="🍎", layout="wide")

CLASSES = list(FRUITS)
LOW_CONF = 0.40  # CLIP probability below this is flagged for a quick human check
NUTR = {"calories": "Calories (kcal)", "protein": "Protein (g)", "carbs": "Carbs (g)", "sugar": "Sugar (g)",
        "fat": "Fat (g)", "fibre": "Fibre (g)", "vitamin_c": "Vitamin C (mg)"}
MACROS = ["protein", "carbs", "fat", "fibre"]
WEIGHT_MODES = ["Typical piece weight", "100 g per fruit"]

st.markdown("""
<style>
.stApp{background:#edf2f0;color:#26383a}
[data-testid="stSidebar"]{background:#e2ebe7;border-right:1px solid #d0ddd7}
.block-container{padding-top:1.5rem;max-width:1400px}
h1,h2,h3,h4{color:#243b38!important;letter-spacing:-.02em}
[data-testid="stMetric"]{background:#fff;border:1px solid #d8e4de;padding:14px 16px;border-radius:14px}
[data-testid="stVerticalBlockBorderWrapper"]{background:#f9fbfa;border-radius:16px}
.hero{background:linear-gradient(120deg,#dce9e1,#f5f8f5);border:1px solid #ccddd2;border-radius:20px;padding:26px 30px;margin-bottom:20px}
.eyebrow{color:#477c61;font-size:.75rem;font-weight:800;letter-spacing:.16em;text-transform:uppercase}
.hero h1{font-size:2.2rem;margin:.4rem 0 .3rem}.hero p{color:#5b7068;margin:0;max-width:720px}
.panel{background:#f9fbfa;border:1px solid #d9e4de;border-radius:16px;padding:16px 20px}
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


def verify_crop(crop):
    """Classify one crop among all supported fruits with CLIP.

    Returns (fruit, probability, margin over 2nd guess, top-3 text). The probability is a
    softmax over the supported fruits, so it is a relative score, not a guarantee.
    """
    model, preprocess, text_features, device = load_clip_verifier()
    tensor = preprocess(crop).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = model.encode_image(tensor)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        probs = (100.0 * feats @ text_features.T).softmax(dim=-1).squeeze(0)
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


def analyze_image(image, conf, iou, max_det):
    detector = load_model()

    def propose(threshold):
        res = detector(image, conf=threshold, iou=iou, max_det=max_det, agnostic_nms=True, verbose=False)[0]
        return [{"box": [int(v) for v in b.xyxy[0].tolist()], "confidence": float(b.conf[0])}
                for b in (res.boxes if res.boxes is not None else [])]

    candidates = remove_duplicate_boxes(propose(conf))
    if not candidates and conf > 0.03:  # nothing found: retry once with a very low threshold
        candidates = remove_duplicate_boxes(propose(0.03))
    whole_image = False
    if not candidates:  # still nothing: classify the whole photo so the user always gets an answer
        candidates, whole_image = [{"box": [0, 0, image.width, image.height], "confidence": 0.0}], True

    dets, annotated = [], image.copy()
    draw = ImageDraw.Draw(annotated)
    for item in candidates:
        x1, y1, x2, y2 = item["box"]
        crop = image.crop((max(0, x1), max(0, y1), min(image.width, x2), min(image.height, y2)))
        if crop.width < 8 or crop.height < 8:
            continue
        name, prob, margin, top3 = verify_crop(crop)  # errors surface in the app instead of failing silently
        low = prob < LOW_CONF or whole_image
        dets.append({
            "fruit": name, "confidence": item["confidence"], "detector_fruit": "box",
            "clip_fruit": name, "verification_score": prob, "verification_margin": margin, "top3": top3,
            "status": ("Low confidence - whole-image guess" if whole_image else
                       "Low confidence - please check" if low else "Confident"),
            "accepted": True, "box": item["box"],
        })
        outline = "#c47a19" if low else "#167a55"
        label = f"{name.title()} {prob:.0%}" + (" ?" if low else "")
        draw.rectangle((x1, y1, x2, y2), outline=outline, width=max(3, image.width // 350))
        text_y = max(0, y1 - 22)
        try:
            draw.rectangle(draw.textbbox((x1, text_y), label), fill=outline)
        except Exception:
            pass
        draw.text((x1, text_y), label, fill="white")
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
        fruit_label = d.get("corrected_fruit", d["fruit"]).title()
        label = (f"{fruit_label} {d.get('verification_score', 0):.0%}" if d.get("verification_score") is not None else fruit_label) if accepted else f"Excluded: {fruit_label}"
        color = "#167a55" if accepted else "#8a9290"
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
            st.info(f"{len(excluded_dets)} detection(s) are excluded from nutrition totals.")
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
        row1 = st.columns(4)
        for col, k in zip(row1, ["calories", "protein", "carbs", "sugar"]):
            col.metric(NUTR[k], f"{totals[k]:.1f}")
        row2 = st.columns(4)
        for col, k in zip(row2, ["fat", "fibre", "vitamin_c"]):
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
    st.markdown("# 🍎 FruitLens AI")
    st.caption("FRUIT INTELLIGENCE PLATFORM")
    page = st.radio("WORKSPACE", ["Analyze fruits", "Fruit library", "History", "About"])
    st.divider()
    mode = st.radio("Weight assumption", WEIGHT_MODES,
                    help="Typical piece weight uses an average size for each fruit. 100 g uses a flat 100 g per detected fruit.")
    st.divider()
    st.caption(f"YOLOv8s-World boxes + CLIP identification · **{len(CLASSES)} fruits** supported · build v4")

st.markdown('<div class="hero"><div class="eyebrow">AI-POWERED FRUIT RECOGNITION</div><h1>Fruit intelligence, at a glance.</h1>'
            f'<p>Upload a photo, detect from {len(CLASSES)} fruits, and see nutrition for each fruit and for the whole image.</p></div>',
            unsafe_allow_html=True)

if page == "Analyze fruits":
    files = st.file_uploader("Choose fruit images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    with st.expander("Detection settings"):
        a, b, c = st.columns(3)
        conf = a.slider("Detection score threshold", 0.02, 0.90, 0.15, 0.01, help="Lower = finds more fruit (and a few false boxes). Crowded fruit bowls work best around 0.05-0.15.")
        iou = b.slider("IoU threshold", 0.10, 0.90, 0.50, 0.05)
        max_det = c.slider("Max detections / image", 10, 200, 100, 10)
    if files:
        cols = st.columns(min(3, len(files)))
        for i, f in enumerate(files):
            cols[i % len(cols)].image(Image.open(BytesIO(f.getvalue())).convert("RGB"), caption=f.name, use_container_width=True)
        if st.button("Run AI analysis", type="primary", use_container_width=True):
            batch, bar = [], st.progress(0)
            for i, f in enumerate(files):
                try:
                    src = Image.open(BytesIO(f.getvalue())).convert("RGB")
                    ann, dets = analyze_image(src, conf, iou, max_det)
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
        st.markdown('<div class="panel"><h3>Start with an image</h3><p class="muted">JPG or PNG with clearly visible fruit works best.</p></div>', unsafe_allow_html=True)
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
**Models:** pretrained YOLOv8s-World finds fruit regions, then CLIP (ViT-B/32) identifies each region among the supported fruits. Its percentage is a relative score, not a guarantee, and low-confidence results are flagged for review. The app includes manual review so users can correct labels and exclude false detections. These models have not been custom-trained on this project's labelled fruit dataset, so recognition is not guaranteed.

**Nutrition:** approximate reference values per 100 g, scaled by a typical piece weight (or 100 g, your choice). Only detections marked Include contribute to totals (all are included by default; you can untick or relabel any of them). The app cannot measure actual fruit weight, edible portion, or ripeness.

**Supported fruits:** {" · ".join(f"{v['emoji']} {k.title()}" for k, v in FRUITS.items())}
""")

st.markdown('<p style="text-align:center;color:#71819a;font-size:.8rem;">FRUITLENS AI · COMPUTER VISION + FRUIT NUTRITION · EDUCATIONAL PROJECT</p>', unsafe_allow_html=True)
