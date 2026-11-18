| target     | modality   | preproc        | model                    | per-subject f1               |   task-level f1 |   pooled f1 |
|:-----------|:-----------|:---------------|:-------------------------|:-----------------------------|----------------:|------------:|
| STAI_class | physio     | global         | Majority                 | 0.128 ± 0.048 [0.115, 0.141] |           0.137 |       0.202 |
| STAI_class | physio     | global         | Stratified               | 0.323 ± 0.070 [0.305, 0.344] |           0.284 |       0.34  |
| STAI_class | physio     | global         | LogReg                   | 0.300 ± 0.116 [0.270, 0.332] |           0.305 |       0.34  |
| STAI_class | physio     | global         | DecisionTree             | 0.300 ± 0.068 [0.280, 0.318] |           0.29  |       0.328 |
| STAI_class | physio     | global         | KNN                      | 0.302 ± 0.086 [0.279, 0.325] |           0.29  |       0.33  |
| STAI_class | physio     | global         | RandomForest             | 0.298 ± 0.116 [0.266, 0.330] |           0.277 |       0.333 |
| STAI_class | physio     | global         | AdaBoost                 | 0.279 ± 0.095 [0.254, 0.304] |           0.269 |       0.32  |
| STAI_class | physio     | global         | RandomForest(shuffled y) | 0.278 ± 0.077 [0.257, 0.299] |           0.257 |       0.307 |
| STAI_class | physio     | subject_minmax | Majority                 | 0.128 ± 0.048 [0.115, 0.141] |           0.137 |       0.202 |
| STAI_class | physio     | subject_minmax | Stratified               | 0.323 ± 0.070 [0.305, 0.344] |           0.284 |       0.34  |
| STAI_class | physio     | subject_minmax | LogReg                   | 0.262 ± 0.097 [0.237, 0.287] |           0.251 |       0.32  |
| STAI_class | physio     | subject_minmax | DecisionTree             | 0.305 ± 0.092 [0.283, 0.331] |           0.3   |       0.327 |
| STAI_class | physio     | subject_minmax | KNN                      | 0.302 ± 0.083 [0.279, 0.323] |           0.293 |       0.321 |
| STAI_class | physio     | subject_minmax | RandomForest             | 0.289 ± 0.099 [0.263, 0.317] |           0.3   |       0.312 |
| STAI_class | physio     | subject_minmax | AdaBoost                 | 0.284 ± 0.089 [0.259, 0.308] |           0.276 |       0.313 |
| STAI_class | physio     | subject_minmax | RandomForest(shuffled y) | 0.258 ± 0.082 [0.236, 0.280] |           0.233 |       0.284 |
| STAI_class | eeg        | global         | Majority                 | 0.134 ± 0.054 [0.120, 0.149] |           0.143 |       0.194 |
| STAI_class | eeg        | global         | Stratified               | 0.319 ± 0.082 [0.296, 0.343] |           0.285 |       0.341 |
| STAI_class | eeg        | global         | LogReg                   | 0.305 ± 0.096 [0.279, 0.330] |           0.302 |       0.355 |
| STAI_class | eeg        | global         | DecisionTree             | 0.305 ± 0.090 [0.281, 0.330] |           0.308 |       0.323 |
| STAI_class | eeg        | global         | KNN                      | 0.279 ± 0.090 [0.254, 0.303] |           0.287 |       0.319 |
| STAI_class | eeg        | global         | RandomForest             | 0.294 ± 0.089 [0.271, 0.319] |           0.28  |       0.329 |
| STAI_class | eeg        | global         | AdaBoost                 | 0.273 ± 0.091 [0.248, 0.297] |           0.287 |       0.319 |
| STAI_class | eeg        | global         | RandomForest(shuffled y) | 0.266 ± 0.071 [0.247, 0.285] |           0.245 |       0.285 |
| STAI_class | eeg        | subject_minmax | Majority                 | 0.134 ± 0.054 [0.120, 0.149] |           0.143 |       0.194 |
| STAI_class | eeg        | subject_minmax | Stratified               | 0.319 ± 0.082 [0.296, 0.343] |           0.285 |       0.341 |
| STAI_class | eeg        | subject_minmax | LogReg                   | 0.278 ± 0.093 [0.253, 0.303] |           0.267 |       0.341 |
| STAI_class | eeg        | subject_minmax | DecisionTree             | 0.306 ± 0.074 [0.286, 0.327] |           0.296 |       0.323 |
| STAI_class | eeg        | subject_minmax | KNN                      | 0.293 ± 0.087 [0.269, 0.315] |           0.283 |       0.328 |
| STAI_class | eeg        | subject_minmax | RandomForest             | 0.296 ± 0.100 [0.268, 0.323] |           0.27  |       0.326 |
| STAI_class | eeg        | subject_minmax | AdaBoost                 | 0.309 ± 0.095 [0.283, 0.334] |           0.293 |       0.358 |
| STAI_class | eeg        | subject_minmax | RandomForest(shuffled y) | 0.286 ± 0.089 [0.261, 0.310] |           0.268 |       0.315 |
| STAI_class | fused      | global         | Majority                 | 0.134 ± 0.054 [0.120, 0.149] |           0.143 |       0.194 |
| STAI_class | fused      | global         | Stratified               | 0.319 ± 0.082 [0.296, 0.343] |           0.285 |       0.341 |
| STAI_class | fused      | global         | LogReg                   | 0.298 ± 0.110 [0.268, 0.327] |           0.311 |       0.339 |
| STAI_class | fused      | global         | DecisionTree             | 0.312 ± 0.086 [0.289, 0.336] |           0.304 |       0.342 |
| STAI_class | fused      | global         | KNN                      | 0.290 ± 0.091 [0.266, 0.315] |           0.278 |       0.322 |
| STAI_class | fused      | global         | RandomForest             | 0.287 ± 0.090 [0.263, 0.312] |           0.27  |       0.323 |
| STAI_class | fused      | global         | AdaBoost                 | 0.292 ± 0.112 [0.261, 0.321] |           0.278 |       0.331 |
| STAI_class | fused      | global         | RandomForest(shuffled y) | 0.261 ± 0.063 [0.245, 0.279] |           0.255 |       0.29  |
| STAI_class | fused      | subject_minmax | Majority                 | 0.134 ± 0.054 [0.120, 0.149] |           0.143 |       0.194 |
| STAI_class | fused      | subject_minmax | Stratified               | 0.319 ± 0.082 [0.296, 0.343] |           0.285 |       0.341 |
| STAI_class | fused      | subject_minmax | LogReg                   | 0.274 ± 0.099 [0.248, 0.301] |           0.263 |       0.344 |
| STAI_class | fused      | subject_minmax | DecisionTree             | 0.308 ± 0.088 [0.285, 0.331] |           0.309 |       0.341 |
| STAI_class | fused      | subject_minmax | KNN                      | 0.298 ± 0.095 [0.274, 0.325] |           0.277 |       0.331 |
| STAI_class | fused      | subject_minmax | RandomForest             | 0.298 ± 0.095 [0.273, 0.325] |           0.304 |       0.32  |
| STAI_class | fused      | subject_minmax | AdaBoost                 | 0.316 ± 0.118 [0.286, 0.348] |           0.314 |       0.349 |
| STAI_class | fused      | subject_minmax | RandomForest(shuffled y) | 0.275 ± 0.084 [0.253, 0.298] |           0.253 |       0.302 |