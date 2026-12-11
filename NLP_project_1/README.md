# Neurova AI: NLP Training Project 1

Classical NLP only: detect Arabic/English, then run the matching sentiment model.

## Files
| File | Job |
|---|---|
| `Preprocessing_pipeline.py` | Cleaning for all 3 models + dataset helpers |
| `English_model.py` / `Arabic_model.py` | Load weights, `predict(text)` |
| `main.py` | Full app: language -> sentiment -> 3-line output |