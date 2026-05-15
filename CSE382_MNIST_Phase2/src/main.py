import sys
import os

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader   import load_mnist
from preprocessing import normalize_pixels, split_dataset, check_class_balance
from features      import extract_flatten, PCAExtractor, extract_hog, HOGScaler
from models        import (get_all_models, SoftmaxRegression, KNN,
                           OvRLinearSVM, DecisionTree)
from evaluation    import (evaluate_and_record, print_results_table,
                           save_results_csv, plot_metric_comparison,
                           compute_metrics)
from utils         import Timer, save_model

from improvements import learning_curves, regularization, cross_validation


def main():
    print("\n" + "="*60)
    print("  CSE382 - Phase 2: MNIST Multi-class Classification")
    print("="*60 + "\n")

    # ── 1. Load & preprocess ────────────────────────────────────────
    X_raw, y = load_mnist()
    X_norm   = normalize_pixels(X_raw)

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X_norm, y)
    check_class_balance(y_train)

    # ── 2. Feature extraction ───────────────────────────────────────
    print("\n[main] Extracting features ...")

    Xf_train = extract_flatten(X_train)
    Xf_val   = extract_flatten(X_val)
    Xf_test  = extract_flatten(X_test)

    pca_ext  = PCAExtractor()
    Xp_train = pca_ext.fit_transform(Xf_train)
    Xp_val   = pca_ext.transform(Xf_val)
    Xp_test  = pca_ext.transform(Xf_test)

    Xh_train_raw = extract_hog(Xf_train)
    Xh_val_raw   = extract_hog(Xf_val)
    Xh_test_raw  = extract_hog(Xf_test)

    hog_scaler = HOGScaler()
    Xh_train   = hog_scaler.fit_transform(Xh_train_raw)
    Xh_val     = hog_scaler.transform(Xh_val_raw)
    Xh_test    = hog_scaler.transform(Xh_test_raw)

    feature_sets = {
        "Flatten": (Xf_train, Xf_val, Xf_test),
        "PCA":     (Xp_train, Xp_val, Xp_test),
        "HOG":     (Xh_train, Xh_val, Xh_test),
    }

    # ── 3. Main experiments (4 models x 3 features = 12) ───────────
    print("\n[main] Training and evaluating models ...\n")
    results = []

    for feat_name, (X_tr, X_v, X_te) in feature_sets.items():
        print(f"--- Feature: {feat_name} -----------------------------------")
        models = get_all_models()

        for model_name, model in models.items():
            print(f"   Training {model_name} ... ", end="", flush=True)
            with Timer() as t:
                model.fit(X_tr, y_train)
            print(f"done ({t})")

            row   = evaluate_and_record(model, X_te, y_test, model_name, feat_name)
            val_m = compute_metrics(y_val, model.predict(X_v))
            print(f"   -> Test Acc={row['Accuracy']:.4f}  F1={row['F1-score']:.4f}  "
                  f"| Val Acc={val_m['Accuracy']:.4f}")
            results.append(row)
            save_model(model, model_name, feat_name)

        print()

    print_results_table(results)
    save_results_csv(results)
    plot_metric_comparison(results)

    # ── 4. Improvement 1: Learning Curves (Flatten, all 4 models) ──
    print("\n" + "="*60)
    print("  Improvement 1: Learning Curves")
    print("="*60)
    model_factories = {
        "Softmax LR":    lambda: SoftmaxRegression(lr=0.1,  n_iters=150, C=1.0),
        "KNN":           lambda: KNN(k=5),
        "Linear SVM":    lambda: OvRLinearSVM(lr=0.01, n_iters=150, C=1.0),
        "Decision Tree": lambda: DecisionTree(max_depth=10, n_thresholds=5),
    }
    learning_curves.run(model_factories, Xf_train, y_train, Xf_val, y_val, "Flatten")

    # ── 5. Improvement 2: Regularization Analysis (Flatten) ────────
    print("\n" + "="*60)
    print("  Improvement 2: L1 vs L2 Regularization (Bias-Variance)")
    print("="*60)
    regularization.run(Xf_train, y_train, Xf_val, y_val, "Flatten")

    # ── 6. Improvement 3: Cross-Validation Hyperparameter Tuning ───
    print("\n" + "="*60)
    print("  Improvement 3: Cross-Validation Hyperparameter Tuning")
    print("="*60)
    cross_validation.run(Xf_train, y_train, Xf_test, y_test, "Flatten")

    print("\n[main] Phase 2 complete. Check outputs/ for all results.\n")


if __name__ == "__main__":
    main()
