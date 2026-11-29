### Table 4.2: Hardware, software and final training configuration

| Parameter               | Value               |
|:------------------------|:--------------------|
| GPU                     | Tesla T4            |
| GPU Memory              | 15.6 GB             |
| PyTorch Version         | 2.11.0+cu130        |
| Python Version          | 3.13                |
| CUDA                    | True                |
| Image Size              | 224 × 224           |
| Batch Size              | 48                  |
| Max Epochs              | 20                  |
| Early Stopping Patience | 4                   |
| Per-Epoch Samples       | 12,000              |
| Learning Rate           | 1e-4 (cosine decay) |
| Weight Decay            | 1e-4                |
| Seeds                   | 0, 1                |
| Mixed Precision         | FP16 (autocast)     |
| Modality Dropout        | 0.3                 |
