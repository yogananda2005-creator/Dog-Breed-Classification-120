# Evaluation report - transfer_efficientnetb0


* Classes: 120 | images readable: 20580 | train/val/test: 14391/3053/3062
* Duplicates: 89 groups (89 redundant files), kept but never split apart
* Unsupported files: 0 | unreadable/corrupt: 0
* Class-weights used: True (max/min ratio 1.69)

## Validation comparison (used for model selection)
| model                   | split      |   top1_accuracy |   top5_accuracy |   macro_f1 |   weighted_f1 |   log_loss |   params |   size_mb |   train_seconds |
|:------------------------|:-----------|----------------:|----------------:|-----------:|--------------:|-----------:|---------:|----------:|----------------:|
| transfer_efficientnetb0 | VALIDATION |       0.861448  |        0.979692 |  0.858388  |     0.860864  |   0.530839 |  4208411 |     35.25 |         14758.5 |
| baseline_cnn            | VALIDATION |       0.0422535 |        0.15493  |  0.0287898 |     0.0295875 |   4.47287  |   420696 |      5.13 |          7375.4 |

## Held-out TEST metrics (evaluated once)
| metric             |        value |
|:-------------------|-------------:|
| n_samples          | 3062         |
| top1_accuracy      |    0.851404  |
| top5_accuracy      |    0.980732  |
| macro_precision    |    0.852548  |
| macro_recall       |    0.847956  |
| macro_f1           |    0.846801  |
| weighted_precision |    0.854834  |
| weighted_recall    |    0.851404  |
| weighted_f1        |    0.8499    |
| log_loss           |    0.521235  |
| ece                |    0.0462851 |

## Most frequent confusions (test)
| true_breed                          | predicted_as                             |   count |   share_of_true_class |
|:------------------------------------|:-----------------------------------------|--------:|----------------------:|
| n02109961-Eskimo_dog                | n02110185-Siberian_husky                 |       8 |              0.380952 |
| n02106030-collie                    | n02106166-Border_collie                  |       8 |              0.363636 |
| n02086240-Shih-Tzu                  | n02098413-Lhasa                          |       7 |              0.21875  |
| n02108000-EntleBucher               | n02107574-Greater_Swiss_Mountain_dog     |       6 |              0.193548 |
| n02113624-toy_poodle                | n02113712-miniature_poodle               |       6 |              0.272727 |
| n02093256-Staffordshire_bullterrier | n02093428-American_Staffordshire_terrier |       6 |              0.272727 |
| n02089973-English_foxhound          | n02089867-Walker_hound                   |       5 |              0.208333 |
| n02097047-miniature_schnauzer       | n02097209-standard_schnauzer             |       5 |              0.217391 |
| n02098413-Lhasa                     | n02086240-Shih-Tzu                       |       5 |              0.178571 |
| n02109961-Eskimo_dog                | n02110063-malamute                       |       5 |              0.238095 |

## Caveats
* Single training run per model (one seed): small differences are not statistically established.
* Near-duplicate images (re-encoded/resized copies) cannot be detected by hashes and may inflate scores.
* Softmax confidence is not a reliable out-of-distribution detector; the model only knows these breeds.
* Grad-CAM is a visual aid, not proof of correct reasoning.