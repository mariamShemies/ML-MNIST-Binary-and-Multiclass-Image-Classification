# Phase 1 — Working Notes

## Key Design Decisions

- **Classes 0 vs 1**: chosen because they are visually different (round loop vs. straight stroke),
  making them an ideal pair for binary classification without trivial results.
- **Feature order**: Flatten → PCA → HOG; each builds on the normalized pixels.
- **PCA components = 50**: experimentally captures > 95 % of variance for this pair.
- **HOG params**: 8×8 cell, 2×2 block, 9 orientations — standard settings for 28×28 images.
- **Validation set**: used during development to confirm no data leakage; final numbers in
  the report come from the held-out test set.

## Experiment Matrix

| Model               | Flatten | PCA | HOG |
|---------------------|---------|-----|-----|
| Logistic Regression |   ✓     |  ✓  |  ✓  |
| KNN (k=5)           |   ✓     |  ✓  |  ✓  |
| Linear SVM          |   ✓     |  ✓  |  ✓  |
| Decision Tree       |   ✓     |  ✓  |  ✓  |

12 total experiments.

## Metric Priority

F1-score is used as the primary ranking metric because class balance is nearly
perfect (0 vs 1 have similar frequencies in MNIST), so accuracy alone is sufficient
— but F1 catches any edge-case precision/recall trade-offs.

## Notes for Phase 2

- Switch from binary (0 vs 1) to all 10 digits (multinomial).
- Add CNN feature extraction, hyperparameter tuning, and ensemble methods.
- Reuse the same pipeline structure — just extend models.py and features.py.
