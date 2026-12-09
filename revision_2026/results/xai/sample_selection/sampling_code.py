def fix_cols(df):
    """Rename the id/label columns to 'id'/'label' (same detection rule as the training script)."""
    ren = {}
    for c in df.columns:
        if c.lower() in ["filename", "file_name", "image", "image_id", "id", "path"] and "id" not in ren.values():
            ren[c] = "id"
        elif c.lower() in ["label", "target", "class", "y"] and "label" not in ren.values():
            ren[c] = "label"
    df = df.rename(columns=ren)
    df["id"] = df["id"].astype(str).str.replace(r"\.tif$", "", regex=True)
    return df


def sample_patches():
    test_df = fix_cols(pd.read_csv(TEST_CSV))
    test_df["row"] = np.arange(len(test_df))          # row index == position in the saved y_prob .npy
    rng = np.random.default_rng(SEED)
    parts = []
    for lab in [1, 0]:
        idx = np.where(test_df["label"].values == lab)[0]
        parts.append(test_df.iloc[rng.choice(idx, N_PER_CLASS, replace=False)])
    s = pd.concat(parts).reset_index(drop=True)
    tr = fix_cols(pd.read_csv(TRAIN_CSV))
    bg_ids = tr["id"].values[np.random.default_rng(SEED + 1).choice(len(tr), SHAP_BACKGROUND, replace=False)]
    return s[["id", "label", "row"]], bg_ids


def done_keys():
