# CRNN Training Guide for Indonesian License Plate OCR

## Why Synthetic Pre-training Works for OCR

Synthetic data generation addresses key challenges in OCR training [[20]][[24]]:

1. **Unlimited Data at Zero Annotation Cost**: Generate millions of perfectly labeled samples without manual annotation [[20]].

2. **Controlled Distribution**: Balance character frequencies, regional codes, and edge cases that may be rare in real datasets [[4]].

3. **Domain Randomization**: Augmentation pipeline simulates real-world conditions (blur, lighting, occlusion) improving model robustness [[21]].

4. **CTC Loss Compatibility**: Synthetic data with clean character boundaries helps CTC alignment converge faster [[30]][[34]].

## Fine-tuning Strategy with Real Indonesian Plates

### Recommended Workflow: