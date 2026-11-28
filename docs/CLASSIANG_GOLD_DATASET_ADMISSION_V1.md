# Archived: Classiang Gold Dataset Admission Contract v1

This single-file manifest format is superseded and is **not accepted by the Gold training entrypoint**.

Use [Classiang Gold Dataset Admission Contract v2](CLASSIANG_GOLD_DATASET_ADMISSION_V2.md). Version 2 stores `train`, `dev`, and `locked_test` in separate files and runs admission and locked-test evaluation in separate processes. This separation is necessary because a single JSON file containing every split cannot keep locked-test labels outside the learner process.

The v1 validator was retained in the integration history but the current validator accepts only schema version 2. Do not create new v1 manifests or treat a v1 report as authorization to train.
