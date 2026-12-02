"""
TruthCheck / VeriNews AI – Dataset Collection, Standardization & Cleaning Script

Downloads public, no-login fake/real news datasets into data/external/, keeps
original ISOT files (data/Fake.csv, data/True.csv) untouched, standardizes all
datasets to:
    text, label (0 = real, 1 = fake), source_dataset
applies shared utils.clean_text() preprocessing, deduplicates, drops short/empty
rows, saves data/combined_news.csv, and prints class balance per dataset.
"""

import os
import zipfile
import pandas as pd
import requests

from utils import clean_text

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
EXT_DIR = os.path.join(DATA_DIR, "external")
OUTPUT_CSV = os.path.join(DATA_DIR, "combined_news.csv")

MIN_RAW_CHARS = 25
MIN_CLEAN_WORDS = 5

DATASET_SOURCES = [
    ("WELFake_Dataset.csv", "https://zenodo.org/api/records/4561253/files/WELFake_Dataset.csv/content"),
    ("IFND.csv", "https://raw.githubusercontent.com/divyani-22/fake-news-detector/main/IFND.csv"),
    ("liar_dataset.zip", "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip"),
    ("Constraint_Train.csv", "https://raw.githubusercontent.com/diptamath/covid_fake_news/main/data/Constraint_Train.csv"),
    ("Constraint_Val.csv", "https://raw.githubusercontent.com/diptamath/covid_fake_news/main/data/Constraint_Val.csv"),
    ("politifact_fake.csv", "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/politifact_fake.csv"),
    ("politifact_real.csv", "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/politifact_real.csv"),
    ("gossipcop_fake.csv", "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/gossipcop_fake.csv"),
    ("gossipcop_real.csv", "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/gossipcop_real.csv"),
]


def ensure_external_datasets():
    """Download public datasets to data/external/ if not already cached locally."""
    os.makedirs(EXT_DIR, exist_ok=True)
    for filename, url in DATASET_SOURCES:
        dest = os.path.join(EXT_DIR, filename)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            continue
        print(f"Downloading {filename}...")
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with open(dest, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)

    liar_dir = os.path.join(EXT_DIR, "liar")
    liar_zip = os.path.join(EXT_DIR, "liar_dataset.zip")
    if os.path.exists(liar_zip) and not os.path.exists(os.path.join(liar_dir, "train.tsv")):
        with zipfile.ZipFile(liar_zip) as zf:
            for member in ("train.tsv", "valid.tsv", "test.tsv", "README"):
                zf.extract(member, liar_dir)


def load_isot():
    """Load local ISOT Fake.csv (1=fake) and True.csv (0=real) without modifying them."""
    fake_path = os.path.join(DATA_DIR, "Fake.csv")
    true_path = os.path.join(DATA_DIR, "True.csv")
    frames = []

    if os.path.exists(true_path):
        df_true = pd.read_csv(true_path)
        frames.append(
            pd.DataFrame(
                {
                    "raw_text": df_true["title"].fillna("").astype(str) + " " + df_true["text"].fillna("").astype(str),
                    "label": 0,
                    "source_dataset": "isot",
                }
            )
        )

    if os.path.exists(fake_path):
        df_fake = pd.read_csv(fake_path)
        frames.append(
            pd.DataFrame(
                {
                    "raw_text": df_fake["title"].fillna("").astype(str) + " " + df_fake["text"].fillna("").astype(str),
                    "label": 1,
                    "source_dataset": "isot",
                }
            )
        )

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["raw_text", "label", "source_dataset"])


def load_welfake():
    """Load WELFake (Zenodo CC-BY-4.0): 0 = real, 1 = fake."""
    path = os.path.join(EXT_DIR, "WELFake_Dataset.csv")
    df = pd.read_csv(path)
    df = df[df["label"].isin([0, 1])].copy()
    return pd.DataFrame(
        {
            "raw_text": df["title"].fillna("").astype(str) + " " + df["text"].fillna("").astype(str),
            "label": df["label"].astype(int),
            "source_dataset": "welfake",
        }
    )


def load_ifnd():
    """Load IFND (Indian Fake News Dataset): TRUE -> 0 (real), Fake -> 1 (fake)."""
    path = os.path.join(EXT_DIR, "IFND.csv")
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    label_norm = df["Label"].fillna("").astype(str).str.strip().str.lower()
    mapped = label_norm.map({"true": 0, "fake": 1})
    valid = mapped.notna()
    return pd.DataFrame(
        {
            "raw_text": df.loc[valid, "Statement"].fillna("").astype(str),
            "label": mapped.loc[valid].astype(int),
            "source_dataset": "ifnd",
        }
    )


def load_liar():
    """
    Load LIAR (train/valid/test):
    Map true/mostly-true -> 0 (real), false/pants-fire -> 1 (fake).
    Exclude half-true and barely-true due to mixed-truth ambiguity.
    """
    liar_dir = os.path.join(EXT_DIR, "liar")
    frames = []
    label_map = {
        "true": 0,
        "mostly-true": 0,
        "false": 1,
        "pants-fire": 1,
    }
    for split_file in ("train.tsv", "valid.tsv", "test.tsv"):
        df = pd.read_csv(os.path.join(liar_dir, split_file), sep="\t", header=None)
        lbl = df[1].fillna("").astype(str).str.strip().str.lower().map(label_map)
        valid = lbl.notna()
        frames.append(
            pd.DataFrame(
                {
                    "raw_text": df.loc[valid, 2].fillna("").astype(str),
                    "label": lbl.loc[valid].astype(int),
                    "source_dataset": "liar",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def load_constraint_covid():
    """Load Constraint COVID-19 Fake News (MIT License): real -> 0, fake -> 1."""
    frames = []
    for fname in ("Constraint_Train.csv", "Constraint_Val.csv"):
        df = pd.read_csv(os.path.join(EXT_DIR, fname))
        lbl = df["label"].fillna("").astype(str).str.strip().str.lower().map({"real": 0, "fake": 1})
        valid = lbl.notna()
        frames.append(
            pd.DataFrame(
                {
                    "raw_text": df.loc[valid, "tweet"].fillna("").astype(str),
                    "label": lbl.loc[valid].astype(int),
                    "source_dataset": "constraint_covid",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def load_fakenewsnet():
    """Load FakeNewsNet (PolitiFact & GossipCop headlines): real -> 0, fake -> 1."""
    specs = [
        ("politifact_real.csv", 0, "fakenewsnet_politifact"),
        ("politifact_fake.csv", 1, "fakenewsnet_politifact"),
        ("gossipcop_real.csv", 0, "fakenewsnet_gossipcop"),
        ("gossipcop_fake.csv", 1, "fakenewsnet_gossipcop"),
    ]
    frames = []
    for fname, label_val, source_name in specs:
        df = pd.read_csv(os.path.join(EXT_DIR, fname))
        frames.append(
            pd.DataFrame(
                {
                    "raw_text": df["title"].fillna("").astype(str),
                    "label": label_val,
                    "source_dataset": source_name,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def build_combined_dataset():
    """Merge, clean with shared clean_text(), filter short/empty rows, deduplicate, and save."""
    ensure_external_datasets()

    loaders = [
        ("isot", load_isot),
        ("welfake", load_welfake),
        ("ifnd", load_ifnd),
        ("liar", load_liar),
        ("constraint_covid", load_constraint_covid),
        ("fakenewsnet", load_fakenewsnet),
    ]

    raw_frames = []
    print("\n--- Raw Loaded Counts ---")
    for name, loader_fn in loaders:
        df_part = loader_fn()
        print(f"  {name:20s}: {len(df_part):7d} rows")
        raw_frames.append(df_part)

    combined = pd.concat(raw_frames, ignore_index=True)
    total_raw = len(combined)

    # Filter empty/extremely short raw strings before cleaning
    combined["raw_text"] = combined["raw_text"].fillna("").astype(str).str.strip()
    combined = combined[combined["raw_text"].str.len() >= MIN_RAW_CHARS].copy()
    after_raw_len = len(combined)

    print(f"\nCleaning {after_raw_len} rows with shared utils.clean_text()...", flush=True)
    combined["text"] = combined["raw_text"].apply(clean_text)

    # Filter rows that became empty or shorter than MIN_CLEAN_WORDS tokens after cleaning
    word_counts = combined["text"].str.split().str.len()
    combined = combined[word_counts >= MIN_CLEAN_WORDS].copy()
    after_clean_len = len(combined)

    # Deduplicate on cleaned text (keeps ISOT first when overlapping with WELFake)
    combined = combined.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    after_dedup = len(combined)

    final_df = combined[["text", "label", "source_dataset"]].copy()
    final_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print("\n--- Cleaning Summary ---")
    print(f"  Total raw loaded         : {total_raw}")
    print(f"  Dropped (<{MIN_RAW_CHARS} raw chars)   : {total_raw - after_raw_len}")
    print(f"  Dropped (<{MIN_CLEAN_WORDS} clean words): {after_raw_len - after_clean_len}")
    print(f"  Dropped (duplicates)     : {after_clean_len - after_dedup}")
    print(f"  Final saved rows         : {after_dedup}")
    print(f"  Saved to                 : {OUTPUT_CSV}")

    print("\n--- Class Balance per Dataset (0 = Real, 1 = Fake) ---")
    balance = (
        final_df.groupby(["source_dataset", "label"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={0: "Real (0)", 1: "Fake (1)"})
    )
    balance["Total"] = balance["Real (0)"] + balance["Fake (1)"]
    print(balance.to_string())
    print("\n--- Overall Class Balance ---")
    print(f"  Real (0): {(final_df['label'] == 0).sum()}")
    print(f"  Fake (1): {(final_df['label'] == 1).sum()}")
    print(f"  Total   : {len(final_df)}")


if __name__ == "__main__":
    build_combined_dataset()
