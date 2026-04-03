# scripts/

Place your executable pipeline scripts here.

Suggested order:
1. `01_prepare_splits.py`
2. `02_preprocess_baseline.py`
3. `03_run_ultrasharp_sr.py`
4. `04_train_resnet50.py`
5. `05_train_vgg16.py`
6. `06_train_inceptionv3.py`
7. `07_evaluate_models.py`
8. `08_generate_gradcam.py`
9. `09_generate_lime.py`
10. `10_generate_shap.py`
11. `11_statistical_analysis.py`

Keep the filenames stable so the README remains easy to follow.
