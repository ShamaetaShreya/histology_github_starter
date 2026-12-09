"""
REVISION RUN - ResNet50, NATIVE images (original 96x96, before 4x UltraSharp)
TWO-STAGE recipe IDENTICAL to the InceptionV3 revision runs; only backbone, input size,
backbone-specific preprocessing and the name of the final stage differ.

SPLIT (identical to InceptionV3, native and 4x):
    split_train_80.csv (176,020) -> shuffled with seed 42 -> first 20% = VALIDATION (35,204), rest = TRAIN (140,816)
    split_test_80.csv  (44,005)  -> independent TEST set: never seen during training, used ONCE at the end
    Checkpoint selection and learning-rate reduction use the validation set only.

RECIPE (same as InceptionV3; every item Reviewer 2, Comment 7 asks for is written to config_<run>.json):
    Backbone            ResNet50, ImageNet weights, BatchNorm always in inference mode (base called with training=False)
    Input               224 x 224 RGB (0-255) -> ResNet50-specific preprocess_input inside the model
    Augmentation        inside the model, train only: RandomFlip(horizontal), RandomRotation(0.05), RandomZoom(0.1)
    Head                GlobalAveragePooling -> Dropout 0.3 -> Dense(1, sigmoid)
    Stage 1             backbone frozen, head only: 8 epochs, Adam 1e-3
    Stage 2             final stage of the backbone unfrozen (ResNet50 conv5 stage, from conv5_block1_1_conv), BatchNorm frozen:
                        12 epochs (epochs 9-20), Adam 1e-5
    LR schedule         ReduceLROnPlateau(val_loss, factor 0.2, patience 2, min 1e-7), both stages
    Checkpoint          best val_loss over both stages (validation set) -> the model evaluated on the test set
    Early stopping      none (fixed 8 + 12 epochs, as for InceptionV3); TerminateOnNaN
    Loss / batch        binary cross-entropy / 32
    Class weighting     none          Decision threshold 0.5          Random seed 42

"Final stage" = the last convolutional stage of each backbone: InceptionV3 last 80 layers (top inception modules),
ResNet50 conv5 (conv5_block1 ... conv5_block3, 32 layers), VGG16 block5 (block5_conv1-3 + pool, 4 layers).

RUN on the VM:
    conda activate tf213
    nohup sh -c "python resnet50_native_2stage.py > train_resnet50_native_2stage.log 2>&1; \\
                 python resnet50_sr4x_2stage.py  > train_resnet50_sr4x_2stage.log 2>&1" &
    tail -f train_resnet50_native_2stage.log
Check after a minute: Train 140816 / Val 35204 / Test 44005 / overlaps 0 / Missing image files 0.

OUTPUT (/path/to/project/results_resnet50_native_2stage/):
    resnet50_native_2stage_best.h5 (evaluated), resnet50_native_2stage_final.h5
    y_true_ / y_pred_ / y_prob_resnet50_native_2stage.npy              (test set, order of split_test_80.csv)
    predictions_resnet50_native_2stage.csv (id, y_true, y_prob, y_pred), val_predictions_resnet50_native_2stage.csv
    confusion_matrix_resnet50_native_2stage.csv/.png, classification_report_resnet50_native_2stage.json, metrics_resnet50_native_2stage.json
    history_resnet50_native_2stage.json, history_stage1/2_resnet50_native_2stage.npy, training_log_resnet50_native_2stage.csv
    curve_accuracy / curve_loss / curve_auc_resnet50_native_2stage.png (stage boundary + selected epoch marked)
    config_resnet50_native_2stage.json, split_ids_resnet50_native_2stage.csv
"""
import os
os.environ.setdefault("PYTHONHASHSEED", "42")
import json
import time
import random
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_io as tfio
from tensorflow import keras
from tensorflow.keras import layers

# =============================
# CONFIGURATION
# =============================
RUN_NAME = "resnet50_native_2stage"
BASE_DIR = "/path/to/project/data/pcam_raw"
TRAIN_CSV = os.path.join(BASE_DIR, "split_train_80.csv")
TEST_CSV = os.path.join(BASE_DIR, "split_test_80.csv")

TRAIN_DIR = os.path.join(BASE_DIR, "train")        # original 96x96 images (CSV selects the ids)
TEST_DIR = os.path.join(BASE_DIR, "train")         # same folder; split_test_80.csv selects the 44,005 test ids
EXPECT_NATIVE = True

ARCH = "ResNet50"
IMG_SIZE = (224, 224)
UNFREEZE_FROM = "conv5_block1_1_conv"     # this layer and every layer after it are trainable in stage 2 (BatchNorm excluded)

# ---- identical to InceptionV3 ----
BATCH_SIZE = 32
SEED = 42
VAL_SPLIT_FROM_TRAIN = 0.2
EPOCHS_STAGE1, LR_STAGE1 = 8, 1e-3
EPOCHS_STAGE2, LR_STAGE2 = 12, 1e-5
DROPOUT = 0.3
MONITOR, MODE = "val_loss", "min"
LR_FACTOR, LR_PATIENCE, LR_MIN = 0.2, 2, 1e-7
THRESHOLD = 0.5

SAVE_DIR = f"/path/to/project/results_{RUN_NAME}"
os.makedirs(SAVE_DIR, exist_ok=True)
P = lambda name: os.path.join(SAVE_DIR, name)
BEST_H5, FINAL_H5 = P(f"{RUN_NAME}_best.h5"), P(f"{RUN_NAME}_final.h5")
NPY_TRUE, NPY_PRED, NPY_PROB = P(f"y_true_{RUN_NAME}.npy"), P(f"y_pred_{RUN_NAME}.npy"), P(f"y_prob_{RUN_NAME}.npy")
HISTORY_JSON, METRICS_JSON, CSV_LOG = P(f"history_{RUN_NAME}.json"), P(f"metrics_{RUN_NAME}.json"), P(f"training_log_{RUN_NAME}.csv")
HIST1_NPY, HIST2_NPY = P(f"history_stage1_{RUN_NAME}.npy"), P(f"history_stage2_{RUN_NAME}.npy")

# =============================
# REPRODUCIBILITY
# =============================
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)
AUTOTUNE = tf.data.AUTOTUNE
for g in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass


def log(*a):
    print(*a, flush=True)


def check_images(folder, expect_native, n=5):
    import glob
    from PIL import Image
    files = sorted(glob.glob(os.path.join(folder, "*.tif")))[:n]
    if not files:
        raise SystemExit(f"STOP: no .tif files in {folder}")
    for f in files:
        with Image.open(f) as im:
            if expect_native and im.size != (96, 96):
                raise SystemExit(f"STOP: {f} is {im.size}; the NATIVE run needs the original 96x96 images.")
            if (not expect_native) and im.size == (96, 96):
                raise SystemExit(f"STOP: {f} is 96x96; the 4x ULTRASHARP run needs the super-resolved images.")
    with Image.open(files[0]) as im:
        log(f"OK: {folder} contains {'native' if expect_native else 'super-resolved'} images, e.g. {im.size}")


# =============================
# DATA (same loader as InceptionV3: float 0-255, first 3 channels, bilinear resize)
# =============================
def decode_tiff_to_rgb(image_bytes):
    image = tfio.experimental.image.decode_tiff(image_bytes)
    image = tf.cast(image, tf.float32)
    image = tf.ensure_shape(image, [None, None, None])
    channels = tf.shape(image)[-1]
    return tf.cond(tf.equal(channels, 1), lambda: tf.image.grayscale_to_rgb(image),
                   lambda: tf.cond(tf.greater(channels, 3), lambda: image[..., :3], lambda: image))


def load_image(path, label):
    image = decode_tiff_to_rgb(tf.io.read_file(path))
    image = tf.image.resize(image, IMG_SIZE)
    return tf.cast(image, tf.float32), tf.reshape(tf.cast(label, tf.float32), (1,))


def make_dataset(df, folder, training=False):
    paths = df["id"].astype(str).apply(lambda x: os.path.join(folder, f"{x}.tif")).values
    labels = df["label"].values.astype("float32")
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(paths), seed=SEED, reshuffle_each_iteration=True)
    return ds.map(load_image, num_parallel_calls=AUTOTUNE).batch(BATCH_SIZE).prefetch(AUTOTUNE)


# =============================
# MODEL (same structure as InceptionV3)
# =============================
def build_model():
    base_model = keras.applications.ResNet50(include_top=False, weights="imagenet", input_shape=IMG_SIZE + (3,))
    base_model.trainable = False
    data_augmentation = keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.05),
                                          layers.RandomZoom(0.1)], name="augmentation")
    inputs = keras.Input(shape=IMG_SIZE + (3,), name="input_image")
    x = data_augmentation(inputs)
    x = keras.applications.resnet50.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(DROPOUT)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="prediction")(x)
    return keras.Model(inputs, outputs, name=RUN_NAME), base_model


def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="binary_crossentropy",
                  metrics=[keras.metrics.BinaryAccuracy(name="accuracy"), keras.metrics.AUC(name="auc"),
                           keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")])


def unfreeze_final_stage(base_model):
    names = [l.name for l in base_model.layers]
    if UNFREEZE_FROM not in names:
        raise SystemExit(f"STOP: layer {UNFREEZE_FROM} not found in {ARCH}")
    start = names.index(UNFREEZE_FROM)
    base_model.trainable = True
    for i, layer in enumerate(base_model.layers):
        layer.trainable = i >= start and not isinstance(layer, layers.BatchNormalization)
    n = sum(1 for l in base_model.layers if l.trainable)
    log(f"Stage 2: {n} of {len(base_model.layers)} {ARCH} layers trainable "
        f"(from {UNFREEZE_FROM} = layer {start}; last {len(names) - start} layers, BatchNorm frozen)")
    return n, len(names) - start


class EpochPrinter(keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        l = logs or {}
        lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        log(f"Epoch {epoch + 1:02d} | loss={l.get('loss', np.nan):.4f} acc={l.get('accuracy', np.nan):.4f} "
            f"auc={l.get('auc', np.nan):.4f} | val_loss={l.get('val_loss', np.nan):.4f} "
            f"val_acc={l.get('val_accuracy', np.nan):.4f} val_auc={l.get('val_auc', np.nan):.4f} | lr={lr:.2e} | "
            f"{time.time() - self.t0:.0f}s")


def merge_histories(h1, h2):
    return {k: [float(x) for x in h1.get(k, [])] + [float(x) for x in h2.get(k, [])] for k in sorted(set(h1) | set(h2))}


def predict(model, ds):
    yt, yp = [], []
    for xb, yb in ds:
        yp.append(model.predict_on_batch(xb).ravel())
        yt.append(yb.numpy().ravel())
    return np.concatenate(yt).astype(int), np.concatenate(yp).astype(float)


def binary_metrics(y_true, y_prob, thr=THRESHOLD):
    y_pred = (y_prob >= thr).astype(int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0))); fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0))); tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); npv = tn / max(tn + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12); f1_neg = 2 * npv * spec / max(npv + spec, 1e-12)
    from scipy.stats import rankdata
    r = rankdata(y_prob); n1 = y_true.sum(); n0 = len(y_true) - n1
    auc = float((r[y_true == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    pc = np.clip(y_prob, 1e-7, 1 - 1e-7)
    bce = float(-np.mean(y_true * np.log(pc) + (1 - y_true) * np.log(1 - pc)))
    return {"n": int(len(y_true)), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": (tp + tn) / len(y_true), "precision": prec, "recall_sensitivity": rec,
            "specificity": spec, "npv": npv, "f1": f1, "f1_macro": (f1 + f1_neg) / 2, "auc": auc, "bce_loss": bce}


def save_outputs(ids, y_true, y_prob, hist, best_epoch):
    pd.DataFrame({"id": ids, "y_true": y_true, "y_prob": np.round(y_prob, 6),
                  "y_pred": (y_prob >= THRESHOLD).astype(int)}).to_csv(P(f"predictions_{RUN_NAME}.csv"), index=False)
    m = binary_metrics(y_true, y_prob)
    with open(P(f"confusion_matrix_{RUN_NAME}.csv"), "w") as f:
        f.write("true\\pred,0,1\n" f"0,{m['tn']},{m['fp']}\n" f"1,{m['fn']},{m['tp']}\n")
    json.dump({"class_0_benign": {"precision_npv": m["npv"], "recall_specificity": m["specificity"], "support": m["tn"] + m["fp"]},
               "class_1_malignant": {"precision": m["precision"], "recall_sensitivity": m["recall_sensitivity"],
                                     "f1": m["f1"], "support": m["tp"] + m["fn"]}, **m},
              open(P(f"classification_report_{RUN_NAME}.json"), "w"), indent=4)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        fig, ax = plt.subplots(figsize=(4.2, 3.6)); ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black", fontsize=12)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
        ax.set_title(RUN_NAME, fontsize=9); fig.tight_layout()
        fig.savefig(P(f"confusion_matrix_{RUN_NAME}.png"), dpi=300); plt.close(fig)
        for met in ["accuracy", "loss", "auc"]:
            if met in hist:
                fig, ax = plt.subplots(figsize=(5, 3.5)); ep = range(1, len(hist[met]) + 1)
                ax.plot(ep, hist[met], label=f"Training {met}")
                if f"val_{met}" in hist:
                    ax.plot(ep, hist[f"val_{met}"], label=f"Validation {met}")
                ax.axvline(EPOCHS_STAGE1 + 0.5, color="black", ls=":", lw=0.8, label="stage 1 | stage 2")
                ax.axvline(best_epoch, color="grey", ls="--", lw=0.8, label="selected epoch")
                ax.set_xlabel("Epoch"); ax.set_ylabel(met); ax.set_title(RUN_NAME, fontsize=9); ax.legend(fontsize=7)
                fig.tight_layout(); fig.savefig(P(f"curve_{met}_{RUN_NAME}.png"), dpi=300); plt.close(fig)
    except Exception as e:
        log("Figures not saved:", e)
    return m


# =============================
# MAIN
# =============================
def main():
    t_start = time.time()
    log(f"TensorFlow {tf.__version__} | GPUs: {tf.config.list_physical_devices('GPU')}")
    log(f"RUN_NAME : {RUN_NAME}\nTRAIN_DIR: {TRAIN_DIR}\nTEST_DIR : {TEST_DIR}")

    full_train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    for d in (full_train_df, test_df):
        d["id"] = d["id"].astype(str).str.replace(r"\.tif$", "", regex=True)

    # ---- split: IDENTICAL to the InceptionV3 code ----
    full_train_df = full_train_df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    val_size = int(len(full_train_df) * VAL_SPLIT_FROM_TRAIN)
    val_df = full_train_df.iloc[:val_size].reset_index(drop=True)
    train_df = full_train_df.iloc[val_size:].reset_index(drop=True)
    log(f"Train rows: {len(train_df)} (malignant {train_df.label.mean():.3f})")
    log(f"Val rows  : {len(val_df)} (malignant {val_df.label.mean():.3f})")
    log(f"Test rows : {len(test_df)} (malignant {test_df.label.mean():.3f})")
    s_tr, s_va, s_te = set(train_df.id), set(val_df.id), set(test_df.id)
    log(f"Overlap train-val: {len(s_tr & s_va)} | train-test: {len(s_tr & s_te)} | val-test: {len(s_va & s_te)} (all must be 0)")
    if s_tr & s_va or s_tr & s_te or s_va & s_te:
        raise SystemExit("STOP: the splits overlap.")
    pd.concat([train_df.assign(split="train"), val_df.assign(split="val"), test_df.assign(split="test")])[["id", "label", "split"]] \
        .to_csv(P(f"split_ids_{RUN_NAME}.csv"), index=False)

    check_images(TRAIN_DIR, EXPECT_NATIVE); check_images(TEST_DIR, EXPECT_NATIVE)
    missing = [i for i in list(train_df.id) + list(val_df.id) if not os.path.exists(os.path.join(TRAIN_DIR, f"{i}.tif"))]
    missing += [i for i in test_df.id if not os.path.exists(os.path.join(TEST_DIR, f"{i}.tif"))]
    log(f"Missing image files: {len(missing)}")
    if missing:
        raise SystemExit(f"STOP: {len(missing)} images not found, e.g. {missing[:3]}")

    train_ds = make_dataset(train_df, TRAIN_DIR, training=True)
    val_ds = make_dataset(val_df, TRAIN_DIR)
    test_ds = make_dataset(test_df, TEST_DIR)

    model, base_model = build_model()
    if os.path.exists(CSV_LOG):
        os.remove(CSV_LOG)                              # fresh log for this run
    callbacks = [
        keras.callbacks.ModelCheckpoint(BEST_H5, monitor=MONITOR, mode=MODE, save_best_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor=MONITOR, mode=MODE, factor=LR_FACTOR, patience=LR_PATIENCE,
                                          min_lr=LR_MIN, verbose=1),
        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.CSVLogger(CSV_LOG, append=True),
        EpochPrinter(),
    ]

    log("\n==================== STAGE 1: TRAIN HEAD (backbone frozen) ====================")
    compile_model(model, LR_STAGE1)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_STAGE1, callbacks=callbacks, verbose=0)
    np.save(HIST1_NPY, h1.history, allow_pickle=True)

    log("\n==================== STAGE 2: FINE-TUNE FINAL STAGE ====================")
    n_trainable, n_unfrozen_span = unfreeze_final_stage(base_model)
    compile_model(model, LR_STAGE2)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_STAGE1 + EPOCHS_STAGE2,
                   initial_epoch=EPOCHS_STAGE1, callbacks=callbacks, verbose=0)
    np.save(HIST2_NPY, h2.history, allow_pickle=True)
    model.save(FINAL_H5)

    hist = merge_histories(h1.history, h2.history)
    json.dump(hist, open(HISTORY_JSON, "w"), indent=4)
    epochs_done = len(hist["loss"])
    best_epoch = int(np.argmin(hist[MONITOR]) + 1)
    log(f"Epochs completed: {epochs_done} | selected (best {MONITOR}) epoch: {best_epoch} "
        f"(stage {'1' if best_epoch <= EPOCHS_STAGE1 else '2'})")

    # ---- evaluate the SELECTED model ONCE on the independent test set ----
    best_model = keras.models.load_model(BEST_H5, compile=False)
    y_val, p_val = predict(best_model, val_ds)
    pd.DataFrame({"id": val_df.id, "y_true": y_val, "y_prob": np.round(p_val, 6)}).to_csv(P(f"val_predictions_{RUN_NAME}.csv"), index=False)
    y_true, y_prob = predict(best_model, test_ds)
    assert np.array_equal(y_true, test_df.label.values.astype(int)), "test order mismatch"
    np.save(NPY_TRUE, y_true); np.save(NPY_PROB, y_prob); np.save(NPY_PRED, (y_prob >= THRESHOLD).astype(int))

    config = {"run_name": RUN_NAME, "architecture": ARCH, "train_dir": TRAIN_DIR, "test_dir": TEST_DIR,
              "train_csv": TRAIN_CSV, "test_csv": TEST_CSV, "n_train": len(train_df), "n_val": len(val_df),
              "n_test": len(test_df), "seed": SEED, "val_split_from_train": VAL_SPLIT_FROM_TRAIN, "img_size": IMG_SIZE,
              "input_normalisation": "keras.applications.resnet50.preprocess_input (inside the model, on 0-255 input)",
              "augmentation": "train only, inside the model: RandomFlip(horizontal), RandomRotation(0.05), RandomZoom(0.1)",
              "head": f"GAP -> Dropout {DROPOUT} -> Dense(1, sigmoid)",
              "stage1": f"backbone frozen, {EPOCHS_STAGE1} epochs, Adam {LR_STAGE1}",
              "stage2": f"from {UNFREEZE_FROM} onward trainable ({n_unfrozen_span} layers, {n_trainable} trainable after "
                        f"freezing BatchNorm), {EPOCHS_STAGE2} epochs, Adam {LR_STAGE2}",
              "batchnorm": "inference mode throughout (base called with training=False); frozen in stage 2",
              "lr_schedule": f"ReduceLROnPlateau({MONITOR}, factor {LR_FACTOR}, patience {LR_PATIENCE}, min_lr {LR_MIN})",
              "early_stopping": "none (fixed 8 + 12 epochs, as InceptionV3); TerminateOnNaN",
              "checkpoint_selection": f"best {MONITOR} on the validation set over both stages",
              "loss": "binary_crossentropy", "batch_size": BATCH_SIZE, "class_weighting": "none",
              "decision_threshold": THRESHOLD, "epochs_completed": epochs_done, "best_epoch": best_epoch,
              "final_lr": hist.get("lr", [None])[-1], "tf_version": tf.__version__,
              "evaluated_model": BEST_H5, "test_set_used": "once, after training"}
    json.dump(config, open(P(f"config_{RUN_NAME}.json"), "w"), indent=4, default=str)

    m_test = save_outputs(test_df.id.tolist(), y_true, y_prob, hist, best_epoch)
    m_val = binary_metrics(y_val, p_val)
    metrics = {"run_name": RUN_NAME, "test": m_test, "validation_selected_model": m_val,
               "train_last_epoch": {k: hist[k][-1] for k in ["loss", "accuracy", "auc"] if k in hist},
               "epochs_completed": epochs_done, "best_epoch": best_epoch,
               "minutes": round((time.time() - t_start) / 60, 1)}
    json.dump(metrics, open(METRICS_JSON, "w"), indent=4)

    log("\n========== RESULT (independent test set, n = 44,005) ==========")
    for k in ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "f1_macro", "auc", "bce_loss"]:
        log(f"{k:20s} {m_test[k]:.4f}")
    log(f"Confusion: TN={m_test['tn']} FP={m_test['fp']} FN={m_test['fn']} TP={m_test['tp']}")
    log(f"Validation accuracy of the selected model: {m_val['accuracy']:.4f}")
    log(f"All outputs saved in {SAVE_DIR}  ({metrics['minutes']} min)")


if __name__ == "__main__":
    main()
