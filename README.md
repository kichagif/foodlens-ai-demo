# FruitLens AI

A Streamlit fruit-detection and nutrition-estimation educational project.

## Run locally

```bash
pip install -r requirements.txt
streamlit run foodlens_app.py
```

## Recognition limitations

The current pipeline uses pretrained YOLOv8-World for fruit-region proposals and CLIP ViT-B/32 as a second model to cross-check each crop. These are general pretrained models, not a fruit-specific model trained on this project's own labelled images. They can still confuse similar fruits, miss small/occluded fruit, or produce incorrect boxes.

The app suppresses strongly overlapping duplicate boxes and flags detections when the two models disagree or CLIP verification is unavailable. Only model-agreement detections contribute to the nutrition estimate. Model scores and CLIP similarities are not calibrated probabilities, and model agreement does not guarantee a correct result.

For a substantial accuracy improvement, train a dedicated object detector on a labelled dataset containing bounding boxes for the fruit classes you want to support. The sample images provided for testing are not, by themselves, a labelled training dataset.
