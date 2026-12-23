# Learner walkthrough

The 1M1B guidelines require an individual submission, understanding of the code and transparent AI assistance. ChatGPT assisted substantially in developing and executing this educational example. Personally rerun the notebook, review the source, and explain results before submitting.

1. Start with data_loader.py: why is the train/test split made before scaling and PCA? What data leakage would otherwise occur?
2. In quantum_models.py, trace one point through the ZZ feature-map gates and the Statevector calculation. Fidelity is the squared inner product of two statevectors; for the same state it is one.
3. Verify that compute–uncompute overlaps agree with direct fidelity in results/metrics.json. Explain why the exact calculation on a classical computer is useful but not a demonstration of hardware speedup.
4. Compare linear and RBF SVMs with the fidelity kernel. A precomputed SVC consumes an NxN similarity matrix during training and a test-by-train matrix for prediction.
5. Trace VQC probabilities: the RealAmplitudes circuit has trainable parameters, parity gives the class-1 probability, and binary cross-entropy is minimized with COBYLA. Inspect the loss plots. Lower training loss does not guarantee higher test accuracy.
6. Inspect the noisy subset. Its 8 test samples mean each prediction changes accuracy by 12.5 percentage points. Normalization changed one prediction in this run; no general claim is justified.
7. Reproduce the test suite and experiment. Record your own run environment, results, and questions. Consider varying the seed or using a validation set instead of choosing settings based on held-out test performance. Report all trials honestly.

The Windows machine's application-control policy blocked a native scikit-learn DLL, while Linux execution succeeded. Use the guided Google Colab notebook or a permitted Python environment. Never disable security controls to run the project.

