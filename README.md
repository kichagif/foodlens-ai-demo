# FruitLens AI

A Streamlit fruit-detection and nutrition-estimation educational project, now with a separate editable 7-day meal-planning workspace.

## Run locally

```bash
pip install -r requirements.txt
streamlit run foodlens_app.py
```

## Recognition limitations

The pipeline uses pretrained YOLOv8-World to find fruit regions and CLIP ViT-B/32 to identify each cropped region among the supported fruits. These are general pretrained models, not a fruit-specific model trained on this project's own labelled images. They can still confuse similar fruits, miss small/occluded fruit, or produce incorrect boxes.

The app suppresses strongly overlapping duplicate boxes and flags low-confidence identifications for review. Included detections contribute to the nutrition estimate. Model scores and CLIP similarities are not calibrated probabilities, and model agreement does not guarantee a correct result.

For a substantial accuracy improvement, train a dedicated object detector on a labelled dataset containing bounding boxes for the fruit classes you want to support. The sample images provided for testing are not, by themselves, a labelled training dataset.


## Smart Diet Planner

Choose a food pattern, dairy preference, foods to avoid, budget preference, and cuisine styles. The planner generates an editable seven-day set of breakfast, lunch, snack, and dinner ideas from the starter international food catalogue. Meals can be replaced with alternatives and exported as CSV.

The catalogue is a starter dataset, not an exhaustive list of every dish worldwide. Add entries in `diet_planner.py` to expand it. The planner provides general meal ideas only; it does not prescribe calorie targets, weight-loss plans, or medical diets. Users with allergies should verify packaging and cross-contamination details.
