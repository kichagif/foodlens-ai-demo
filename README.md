# FruitLens AI 🍎

Streamlit app that detects fruits in photos (YOLOv8s-World) and shows nutrition **per individual fruit** and **in total**, with charts, a searchable fruit library and CSV export.

- 76 supported fruits (citrus, pome/stone, berries, tropical, melons, dried and more)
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

## Notes
The detector is pretrained and prompted with fruit names; it is not custom-trained. Nutrition values are approximate educational references.
