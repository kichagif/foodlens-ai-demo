# FruitLens AI

A Streamlit fruit-detection and approximate nutrition dashboard.

## What's improved in this version

- Uses class-agnostic YOLO NMS and a second high-overlap suppression pass to reduce duplicate boxes across fruit labels.
- Compares the detector's fruit label with a CLIP crop-level suggestion.
- Does **not** silently replace the detector label when CLIP disagrees. Disagreements are marked **Needs review** and excluded from nutrition totals, helping prevent incorrect labels from producing misleading totals.
- Shows the CLIP suggestion, similarity and top-two margin in the detection table.
- Keeps the fruit library, nutrition estimates, history, CSV export and multi-image upload workflow.

## Important accuracy note

This app still uses pretrained YOLOv8-World and CLIP models; it is not a custom-trained fruit detector. The CLIP similarity is not a calibrated probability. These changes reduce duplicate detections and make model disagreement visible, but they cannot guarantee correct recognition. A genuinely higher-accuracy model requires a labelled dataset with bounding boxes and training/validation examples for every supported fruit.

The eight sample images supplied for initial testing are useful as a small smoke-test set, but they are not enough to train a reliable detector. They are not bundled in this source archive.

## Run locally

```bash
pip install -r requirements.txt
streamlit run foodlens_app.py
```

The first run downloads the pretrained model weights. An internet connection is required for that initial download. CLIP is an optional verifier at runtime; if it cannot load, the app falls back to detector-only labels and shows that status.

## Deploy

Upload the contents of this folder to the GitHub repository used by your Streamlit deployment. Keep `requirements.txt`, `fruit_data.py`, `foodlens_app.py`, `packages.txt`, `runtime.txt`, and `.streamlit/config.toml` together.
