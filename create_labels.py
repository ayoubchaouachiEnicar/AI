import pandas as pd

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

df = pd.DataFrame(rows)
df.to_csv("labels.csv", index=False)
print(f"✓ Created labels.csv with {len(df)} rows")
print(f"Sample:\n{df.head(3)}")
