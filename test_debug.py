import os
import sys

print("Python:", sys.version)
print("CWD:", os.getcwd())
print("Files before:", [f for f in os.listdir('.') if not f.startswith('.')])

import pandas as pd
print("Pandas version:", pd.__version__)

# Test reading file
with open("list_patition_label.txt", "r") as f:
    first_lines = [f.readline() for _ in range(3)]
print("First lines:", first_lines)

# Test full process
rows = []
with open("list_patition_label.txt", "r") as f:
    for line in f:
        name, label = line.strip().split()
        split = "train" if name.startswith("train_") else "test"
        image_name = name.replace(".jpg", "_aligned.jpg")
        rows.append({
            "split": split,
            "image": image_name,
            "label": int(label)
        })

print(f"Total rows: {len(rows)}")
print(f"First row: {rows[0]}")
print(f"Last row: {rows[-1]}")

df = pd.DataFrame(rows)
print(f"DataFrame shape: {df.shape}")
print(f"First 3 rows:\n{df.head(3)}")

df.to_csv("labels.csv", index=False)
print("CSV file created!")

print("Files after:", [f for f in os.listdir('.') if not f.startswith('.')])

# Verify file exists
if os.path.exists("labels.csv"):
    size = os.path.getsize("labels.csv")
    print(f"✓ labels.csv exists! Size: {size} bytes")
else:
    print("✗ labels.csv NOT FOUND!")
