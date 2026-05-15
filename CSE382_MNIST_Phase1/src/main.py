import sys
import os

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader    import load_mnist_binary
from preprocessing  import normalize_pixels, split_dataset, check_class_balance
from features       import extract_flatten, PCAExtractor, extract_hog, HOGScaler
from models         import get_all_models
from evaluation     import (evaluate_and_record, print_results_table,
                            save_results_csv, plot_metric_comparison)
from utils          import Timer, save_model


def main():
    print("\n" + "="*60)
    print("  CSE382 - Phase 1: MNIST Binary Classification")
    print("="*60 + "\n")

    X_raw, y = load_mnist_binary()
    X_norm = normalize_pixels(X_raw)

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X_norm, y)
    check_class_balance(y_train)

    print("\n[main] Extracting features ...")

    Xf_train = extract_flatten(X_train)
    Xf_val   = extract_flatten(X_val)
    Xf_test  = extract_flatten(X_test)

    # Fit PCA using only training data
    pca_ext = PCAExtractor()
    Xp_train = pca_ext.fit_transform(Xf_train)
    Xp_val   = pca_ext.transform(Xf_val)
    Xp_test  = pca_ext.transform(Xf_test)

    Xh_train_raw = extract_hog(Xf_train)
    Xh_val_raw   = extract_hog(Xf_val)
    Xh_test_raw  = extract_hog(Xf_test)

    hog_scaler = HOGScaler()
    Xh_train = hog_scaler.fit_transform(Xh_train_raw)
    Xh_val   = hog_scaler.transform(Xh_val_raw)
    Xh_test  = hog_scaler.transform(Xh_test_raw)

    feature_sets = {
        "Flatten": (Xf_train, Xf_val, Xf_test),
        "PCA":     (Xp_train, Xp_val, Xp_test),
        "HOG":     (Xh_train, Xh_val, Xh_test),
    }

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

            row = evaluate_and_record(model, X_te, y_test, model_name, feat_name)
            results.append(row)

            # Validation is just printed for comparison
            from evaluation import compute_metrics
            val_m = compute_metrics(y_val, model.predict(X_v))
            print(f"   -> Test  Acc={row['Accuracy']:.4f}  "
                  f"F1={row['F1-score']:.4f}  |  "
                  f"Val Acc={val_m['Accuracy']:.4f}")

            save_model(model, model_name, feat_name)

        print()

    print_results_table(results)
    save_results_csv(results)
    plot_metric_comparison(results)

    print("[main] All done. Check outputs/ for metrics, plots, and saved models.\n")


if __name__ == "__main__":
    main()
