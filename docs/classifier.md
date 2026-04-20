# Using the MVTec category classifier from Python

## Setup

Either install the package in editable mode:

```bash
pip install -e .
```

...or prepend `src/` to `sys.path` at the top of your file:

```python
import sys
sys.path.insert(0, "src")
```

You also need a trained checkpoint at `checkpoints/classifier/best.pt`
(produced by `python scripts/train_classifier.py`).

## Minimal example

```python
from itermask2d.classification import CategoryPredictor

predictor = CategoryPredictor("checkpoints/classifier/best.pt")

result = predictor.predict("dataset/bottle/test/broken_large/000.png")
print(result["category"])     # 'bottle'
print(result["confidence"])   # 0.9987
```

## Full result shape

```python
{
    "category":   "bottle",
    "confidence": 0.9987,
    "topk":       [("bottle", 0.9987), ("pill", 0.0008), ("capsule", 0.0003)],
    "probs":      {"bottle": 0.9987, "cable": 0.0001, ..., "zipper": 0.0000},
}
```

## API

```python
CategoryPredictor(ckpt_path, device=None)
# device = None -> auto ('cuda' if available, else 'cpu')

predictor.predict(
    image,      # str | pathlib.Path | PIL.Image.Image
    tta=True,   # horizontal-flip test-time augmentation
    topk=3,
) -> dict
```

Attributes you can read:

```python
predictor.categories   # ['bottle', 'cable', ..., 'zipper']
predictor.device       # 'cuda' | 'cpu'
predictor.image_size   # 224
```

## Passing an in-memory image

```python
from PIL import Image
import io

# from an HTTP upload, bytes, etc.
img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
result = predictor.predict(img, tta=False)
```

## Batch of files

```python
paths = ["a.png", "b.png", "c.png"]
results = [predictor.predict(p, tta=False) for p in paths]
```

(For high-throughput batched inference, use `predictor.model` directly with a
pre-built tensor batch — see `scripts/bench_classifier.py`.)

## Tips

- **Load once per process.** `CategoryPredictor(...)` reads the checkpoint and
  moves ~28M parameters onto the device. Reuse the instance.
- **Warm up** after construction so the first user call isn't cold:
  `predictor.predict(Image.new("RGB", (224, 224)))`.
- **Turn off TTA** (`tta=False`) to roughly halve latency at the cost of ~0.1%
  accuracy — TTA runs the model twice (original + horizontal flip).
- **Device override**: `CategoryPredictor(ckpt, device="cpu")` to force CPU.

## FastAPI sketch

```python
from fastapi import FastAPI, UploadFile
from PIL import Image
import io
from itermask2d.classification import CategoryPredictor

app = FastAPI()
predictor = CategoryPredictor("checkpoints/classifier/best.pt")
predictor.predict(Image.new("RGB", (224, 224)))   # warmup

@app.post("/classify")
async def classify(file: UploadFile):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    r = predictor.predict(img, tta=False)
    return {"category": r["category"], "confidence": r["confidence"]}
```
