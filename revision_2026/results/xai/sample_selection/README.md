# Proof that the 200 XAI patches were randomly and independently selected

## 1. The three architectures used the identical patches

MD5 checksums of the sample files written by each evaluation run:

```
af3f6f82e2538f0a5e72bcc9e1241e43  sample_patches_ResNet50.csv
af3f6f82e2538f0a5e72bcc9e1241e43  sample_patches_VGG16.csv
af3f6f82e2538f0a5e72bcc9e1241e43  sample_patches_InceptionV3.csv
```

All three are byte-identical (verified with `cmp`). Every cross-architecture comparison is
therefore on exactly the same images.

## 2. The draw is reproducible

`reproduce_the_draw.txt` shows the sampling rule re-run independently from the hold-out
predictions file. The reproduced identifiers match the shipped file exactly, in the same order.
Anyone can repeat this.

## 3. The sampling happened before anything was measured

`sampling_code.py` is the `sample_patches()` function as it appears in all three evaluation
scripts. It is called once in `main()`, before any model is loaded and before any explanation is
computed. Selection cannot depend on model behaviour, because no model has run yet.

The rule: draw 100 patches with `label == 1` and 100 with `label == 0`, without replacement, from
`split_test_80.csv` only, using NumPy's PCG64 generator seeded with 2026.

## 4. The sample is spread across the hold-out set

The selected patches occupy rows 104 to 43,642 of the 44,005-patch hold-out file — no clustering
at either end, no contiguous block.

## 5. Class balance is exact by construction

100 malignant, 100 benign. The hold-out set is 40.5% malignant, so the sample deliberately
over-represents malignant patches to give the localization metrics (which are defined only on
malignant patches) 100 observations rather than 81.

## Files

| File | Contents |
|---|---|
| `sample_patches.csv` | the 200 patch identifiers, labels and hold-out row indices (identical for all three architectures) |
| `sampling_code.py` | the selection function, as run |
| `reproduce_the_draw.txt` | independent reproduction of the draw |
