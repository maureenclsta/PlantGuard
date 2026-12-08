# 08. Transfer Learning Model Comparison

## 1. Overview

This experiment evaluates three pretrained deep learning models for plant species and disease classification in the PlantGuard AI application:

- MobileNetV2
- ResNet50
- EfficientNet-B0

All models use ImageNet pretrained weights and are adapted to classify 41 classes from the PlantGuard dataset. Each model is evaluated using the same training, validation, and test splits.

The test dataset consists of 1,419 images. Model performance is evaluated using Accuracy, Macro Precision, Macro Recall, and Macro F1-score. Computational efficiency is also considered through inference time and model size.

## 2. Transfer Learning Configuration

The three models use transfer learning with their pretrained backbones frozen and their final classification layers replaced to support the 41 target classes.

The main training configuration is:

| Configuration | Value |
|---|---|
| Input Image Size | 224 × 224 |
| Number of Classes | 41 |
| Pretrained Weights | ImageNet |
| Optimizer | AdamW |
| Learning Rate | 0.001 |
| Weight Decay | 0.01 |
| Loss Function | CrossEntropyLoss |
| Batch Size | 16 |
| Training Epochs | 5 |
| Training Device | CPU |

The training dataset uses image augmentation, while validation and test datasets use resizing, center cropping, and ImageNet normalization.

## 3. Transfer Learning Results

### 3.1 Classification Performance

The evaluation results are summarized below:

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| MobileNetV2 | 90.70% | 95.19% | 90.43% | 92.30% |
| ResNet50 | 94.36% | 97.25% | 94.08% | 95.41% |
| EfficientNet-B0 | 90.20% | 92.53% | 90.37% | 90.86% |

ResNet50 achieved the highest classification performance among the three models, with 94.36% accuracy and a 95.41% Macro F1-score.

MobileNetV2 also achieved competitive results, with a 92.30% Macro F1-score. EfficientNet-B0 obtained the lowest Macro F1-score among the three models, at 90.86%.

These results indicate that ResNet50 provides the strongest classification performance in this experiment.

### 3.2 Computational Efficiency

The computational efficiency results are presented below:

| Model | Inference Time (sec/image) | Model Size (MB) |
|---|---:|---:|
| MobileNetV2 | 0.0344 | 9.32 |
| ResNet50 | 0.1444 | 90.94 |
| EfficientNet-B0 | 0.0474 | 16.18 |

MobileNetV2 demonstrated the best computational efficiency, with the fastest recorded inference time and the smallest model size.

EfficientNet-B0 required more resources than MobileNetV2 but remained considerably smaller and faster than ResNet50.

ResNet50 had the highest computational requirements, with the largest model size and longest inference time.

**Measurement note:** Transfer learning inference was measured using a CPU environment, while the baseline CNN evaluation was performed using CUDA. Therefore, their inference times should not be directly compared as an equivalent hardware benchmark.

The reported transfer learning model sizes were measured using the saved checkpoint files, which include training-related information such as optimizer state. They are not directly equivalent to inference-only model weight sizes.

## 4. Comparison with Baseline CNN

The transfer learning models were also compared with the baseline CNN developed in the earlier experiment.

The baseline CNN achieved the following test results:

| Metric | Baseline CNN |
|---|---:|
| Accuracy | 52.64% |
| Macro Precision | 51.02% |
| Macro Recall | 58.08% |
| Macro F1 | 49.18% |

The transfer learning models achieved substantially higher classification metrics than the baseline CNN.

ResNet50 achieved the highest Accuracy and Macro F1-score among all evaluated models. MobileNetV2 and EfficientNet-B0 also outperformed the baseline CNN in the reported classification metrics.

However, the experiments were conducted with different training configurations. The baseline CNN used class weights to address class imbalance, while the transfer learning experiments did not use class weights. Their weight decay settings also differed.

Additionally, the baseline CNN was evaluated using CUDA, whereas transfer learning inference measurements were performed using CPU.

Therefore, the results demonstrate the classification performance obtained by each experiment, but they should not be interpreted as a fully controlled comparison of training configurations or hardware efficiency.

## 5. Overall Analysis

Based on the experimental results, each transfer learning model has different strengths:

- **ResNet50:** Achieved the highest classification performance, making it a strong candidate when prediction accuracy is the main priority.
- **MobileNetV2:** Provided the best computational efficiency, with the smallest checkpoint size and fastest recorded inference time.
- **EfficientNet-B0:** Offered an intermediate balance between classification performance, inference time, and model size.

Overall, transfer learning provided a significant improvement in classification performance compared with the baseline CNN.

ResNet50 is the strongest model in terms of classification metrics, while MobileNetV2 is a suitable alternative for applications that prioritize lightweight deployment.

## 6. Conclusion and Model Selection

Based on the current experimental results, ResNet50 is the leading candidate because it achieved the highest accuracy and Macro F1-score.

However, MobileNetV2 may be more suitable for deployment environments with limited computational resources due to its smaller checkpoint size and faster recorded inference time.

The final model selection should consider the deployment requirements of the PlantGuard AI application, including inference performance, available resources, and compatibility with the Grad-CAM and FastAPI implementation.

The selected model will be prepared for integration with the application after coordination with the deployment team.