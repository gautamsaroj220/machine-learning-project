| target     | modality   | preproc        | model                    | per-subject f1               |   task-level f1 |   pooled f1 |
|:-----------|:-----------|:---------------|:-------------------------|:-----------------------------|----------------:|------------:|
| NASA_class | physio     | global         | Majority                 | 0.202 ± 0.056 [0.187, 0.217] |           0.182 |       0.21  |
| NASA_class | physio     | global         | Stratified               | 0.337 ± 0.075 [0.318, 0.358] |           0.309 |       0.355 |
| NASA_class | physio     | global         | LogReg                   | 0.395 ± 0.134 [0.359, 0.433] |           0.402 |       0.424 |
| NASA_class | physio     | global         | DecisionTree             | 0.363 ± 0.103 [0.336, 0.390] |           0.365 |       0.374 |
| NASA_class | physio     | global         | KNN                      | 0.358 ± 0.138 [0.322, 0.397] |           0.36  |       0.401 |
| NASA_class | physio     | global         | RandomForest             | 0.402 ± 0.129 [0.367, 0.437] |           0.404 |       0.434 |
| NASA_class | physio     | global         | AdaBoost                 | 0.368 ± 0.130 [0.333, 0.404] |           0.363 |       0.387 |
| NASA_class | physio     | global         | RandomForest(shuffled y) | 0.241 ± 0.065 [0.223, 0.257] |           0.223 |       0.264 |
| NASA_class | physio     | subject_minmax | Majority                 | 0.202 ± 0.056 [0.187, 0.217] |           0.182 |       0.21  |
| NASA_class | physio     | subject_minmax | Stratified               | 0.337 ± 0.075 [0.318, 0.358] |           0.309 |       0.355 |
| NASA_class | physio     | subject_minmax | LogReg                   | 0.376 ± 0.135 [0.337, 0.412] |           0.386 |       0.409 |
| NASA_class | physio     | subject_minmax | DecisionTree             | 0.338 ± 0.104 [0.309, 0.364] |           0.329 |       0.375 |
| NASA_class | physio     | subject_minmax | KNN                      | 0.338 ± 0.112 [0.309, 0.368] |           0.341 |       0.367 |
| NASA_class | physio     | subject_minmax | RandomForest             | 0.399 ± 0.134 [0.360, 0.435] |           0.407 |       0.412 |
| NASA_class | physio     | subject_minmax | AdaBoost                 | 0.404 ± 0.138 [0.368, 0.444] |           0.428 |       0.421 |
| NASA_class | physio     | subject_minmax | RandomForest(shuffled y) | 0.259 ± 0.058 [0.245, 0.273] |           0.244 |       0.288 |
| NASA_class | eeg        | global         | Majority                 | 0.202 ± 0.055 [0.187, 0.217] |           0.182 |       0.21  |
| NASA_class | eeg        | global         | Stratified               | 0.330 ± 0.084 [0.308, 0.353] |           0.301 |       0.351 |
| NASA_class | eeg        | global         | LogReg                   | 0.334 ± 0.104 [0.304, 0.362] |           0.331 |       0.366 |
| NASA_class | eeg        | global         | DecisionTree             | 0.337 ± 0.108 [0.308, 0.364] |           0.323 |       0.37  |
| NASA_class | eeg        | global         | KNN                      | 0.306 ± 0.106 [0.275, 0.332] |           0.309 |       0.34  |
| NASA_class | eeg        | global         | RandomForest             | 0.320 ± 0.136 [0.284, 0.358] |           0.29  |       0.346 |
| NASA_class | eeg        | global         | AdaBoost                 | 0.324 ± 0.110 [0.294, 0.352] |           0.322 |       0.345 |
| NASA_class | eeg        | global         | RandomForest(shuffled y) | 0.249 ± 0.071 [0.230, 0.268] |           0.228 |       0.278 |
| NASA_class | eeg        | subject_minmax | Majority                 | 0.202 ± 0.055 [0.187, 0.217] |           0.182 |       0.21  |
| NASA_class | eeg        | subject_minmax | Stratified               | 0.330 ± 0.084 [0.308, 0.353] |           0.301 |       0.351 |
| NASA_class | eeg        | subject_minmax | LogReg                   | 0.319 ± 0.117 [0.289, 0.348] |           0.314 |       0.356 |
| NASA_class | eeg        | subject_minmax | DecisionTree             | 0.347 ± 0.102 [0.322, 0.376] |           0.326 |       0.354 |
| NASA_class | eeg        | subject_minmax | KNN                      | 0.295 ± 0.086 [0.271, 0.318] |           0.301 |       0.323 |
| NASA_class | eeg        | subject_minmax | RandomForest             | 0.352 ± 0.100 [0.326, 0.380] |           0.359 |       0.37  |
| NASA_class | eeg        | subject_minmax | AdaBoost                 | 0.358 ± 0.102 [0.330, 0.387] |           0.34  |       0.389 |
| NASA_class | eeg        | subject_minmax | RandomForest(shuffled y) | 0.264 ± 0.065 [0.246, 0.281] |           0.233 |       0.273 |
| NASA_class | fused      | global         | Majority                 | 0.202 ± 0.055 [0.187, 0.217] |           0.182 |       0.21  |
| NASA_class | fused      | global         | Stratified               | 0.330 ± 0.084 [0.308, 0.353] |           0.301 |       0.351 |
| NASA_class | fused      | global         | LogReg                   | 0.389 ± 0.128 [0.354, 0.426] |           0.387 |       0.426 |
| NASA_class | fused      | global         | DecisionTree             | 0.359 ± 0.083 [0.337, 0.382] |           0.343 |       0.375 |
| NASA_class | fused      | global         | KNN                      | 0.333 ± 0.113 [0.304, 0.364] |           0.317 |       0.374 |
| NASA_class | fused      | global         | RandomForest             | 0.403 ± 0.138 [0.366, 0.442] |           0.428 |       0.425 |
| NASA_class | fused      | global         | AdaBoost                 | 0.390 ± 0.137 [0.353, 0.428] |           0.379 |       0.402 |
| NASA_class | fused      | global         | RandomForest(shuffled y) | 0.256 ± 0.075 [0.237, 0.277] |           0.224 |       0.269 |
| NASA_class | fused      | subject_minmax | Majority                 | 0.202 ± 0.055 [0.187, 0.217] |           0.182 |       0.21  |
| NASA_class | fused      | subject_minmax | Stratified               | 0.330 ± 0.084 [0.308, 0.353] |           0.301 |       0.351 |
| NASA_class | fused      | subject_minmax | LogReg                   | 0.397 ± 0.134 [0.359, 0.434] |           0.411 |       0.426 |
| NASA_class | fused      | subject_minmax | DecisionTree             | 0.360 ± 0.071 [0.339, 0.378] |           0.347 |       0.368 |
| NASA_class | fused      | subject_minmax | KNN                      | 0.329 ± 0.103 [0.302, 0.357] |           0.314 |       0.36  |
| NASA_class | fused      | subject_minmax | RandomForest             | 0.425 ± 0.146 [0.386, 0.465] |           0.429 |       0.435 |
| NASA_class | fused      | subject_minmax | AdaBoost                 | 0.403 ± 0.140 [0.365, 0.442] |           0.409 |       0.415 |
| NASA_class | fused      | subject_minmax | RandomForest(shuffled y) | 0.255 ± 0.064 [0.238, 0.272] |           0.236 |       0.271 |