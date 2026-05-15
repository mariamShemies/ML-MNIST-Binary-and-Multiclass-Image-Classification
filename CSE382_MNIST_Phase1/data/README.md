# Data

The MNIST dataset is **downloaded automatically** on first run using
`sklearn.datasets.fetch_openml("mnist_784", version=1)`.

It is cached at `~/scikit_learn_data/` by default, so subsequent runs
are fast (no re-download needed).

**No manual download is required.**

## Dataset Details

| Property         | Value                          |
|------------------|-------------------------------|
| Source           | OpenML #554 (mnist_784)       |
| Total samples    | 70 000                         |
| Image size       | 28 × 28 pixels (grayscale)    |
| Feature vector   | 784 raw pixel values          |
| Classes used     | Digit 0 and Digit 1 only      |
| Binary samples   | ≈ 14 780 (after filtering)    |
| Label encoding   | Digit 0 → label 0, Digit 1 → label 1 |
