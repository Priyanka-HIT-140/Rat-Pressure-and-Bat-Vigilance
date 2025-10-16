# HIT140 Assessment 3 – GroupNN Project

> Replace **GroupNN** with your real group number.

## Structure
```
notebooks/HIT140_A3_GroupNN_Final.ipynb
code/HIT140_A3_GroupNN_Final.py
figures/              # saved PNG figures (F1–F4)
tables/               # saved CSV tables (T_*)
data/raw/             # put dataset1.csv and dataset2.csv here
requirements.txt
README.md
```

## How to run (Colab)
1. Upload this whole folder to Google Drive → `MyDrive/HIT140_A3`.
2. Open `notebooks/HIT140_A3_GroupNN_Final.ipynb` in **Colab**.
3. Put `dataset1.csv` and `dataset2.csv` into `data/raw/` (inside the same project folder).
4. Run the notebook top to bottom. Outputs are saved to `/figures` and `/tables`.

## How to run (local Python)
```bash
pip install -r requirements.txt
python code/HIT140_A3_GroupNN_Final.py
```
Figures will appear in `figures/`, tables in `tables/`.

## Notes
- Ensure column names in your datasets match or adapt the detection logic in the notebook/script.
- Keep **Python-only** analysis to comply with unit rules.
