# Raw data folder

Place the Kaggle Chest X-Ray Pneumonia dataset here before running training.

Expected structure:

```text
data/raw/chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

The training script also supports passing another dataset location with:

```bash
python -m src.train --data-dir path/to/chest_xray
```
