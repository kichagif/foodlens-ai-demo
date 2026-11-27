# FruitLens AI 🍎

Streamlit app that detects fruits in photos (YOLOv8s-World + CLIP crop verification) and shows nutrition **per individual fruit** and **in total**, with charts, a searchable fruit library and CSV export.

- 76 supported fruits (citrus, pome/stone, berries, tropical, melons, dried and more)
- YOLO-World proposes fruit regions; CLIP (ViT-B/32) independently re-ranks each detected crop
- Per-fruit cards: calories, protein, carbs, sugar, fat, fibre, vitamin C for one piece + subtotal
- Total tab: image totals, macronutrient chart, calorie-share donut, subtotal table
- Weight option: typical piece weight or flat 100 g

## Run
```bash
pip install -r requirements.txt
streamlit run foodlens_app.py
```
Deploy on Streamlit Community Cloud with `foodlens_app.py` as the main file.

## Add a fruit
Add one line to `RAW` in `fruit_data.py`:
`name|emoji|category|kcal|protein|carbs|sugar|fat|fibre|vitaminC|piece_g` (leave a value blank if unknown).

## Recognition notes
The detector and CLIP verifier are both pretrained models; neither is fine-tuned on a FruitLens-labelled dataset. CLIP selects the closest match from the 76 supported fruit names, so it can still make mistakes and its similarity score is not a calibrated probability. The detections table shows the detector's first guess alongside the CLIP result so you can audit disagreements.

For dependable production-grade accuracy, collect and label representative photos for each supported fruit (different varieties, lighting, backgrounds, ripeness and camera angles), then fine-tune and validate a dedicated classifier/detector on a held-out test set. Do not describe the results as perfect until that validation supports it.

Nutrition values are approximate educational references.
