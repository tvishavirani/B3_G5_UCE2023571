# convert_fer2013.py
import os
import numpy as np
import pandas as pd
from PIL import Image

# Path to your downloaded CSV
CSV_PATH = "fer2013.csv"   # agar file ka name different ho toh change karo
OUT_DIR = "data"

# Mapping used in your project (consistent with camera.py)
label_map = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "neutral",
    5: "sad",
    6: "surprise"
}

# Create output folders
for split in ("train", "test"):
    for lbl in label_map.values():
        folder = os.path.join(OUT_DIR, split, lbl)
        os.makedirs(folder, exist_ok=True)

# Read CSV
df = pd.read_csv(CSV_PATH)

# FER2013 has columns: emotion, pixels, Usage
# We'll put "Training" -> train, others -> test
counts = {"train":0, "test":0}
for idx, row in df.iterrows():
    emotion = int(row['emotion'])
    pixels = row['pixels']
    usage = row.get('Usage', 'Training')  # default to Training if absent

    # Convert pixels string to image
    pixels = np.fromstring(pixels, dtype=int, sep=' ')
    if pixels.size != 48*48:
        continue
    img = pixels.reshape(48,48).astype(np.uint8)
    pil = Image.fromarray(img)

    split = "train" if usage.lower().startswith("train") else "test"
    label_name = label_map.get(emotion, str(emotion))
    out_folder = os.path.join(OUT_DIR, split, label_name)

    fname = f"{split}_{label_name}_{idx}.png"
    pil.save(os.path.join(out_folder, fname))
    counts[split] += 1

print("Done. Saved images counts:", counts)
