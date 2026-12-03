| Model | Part | Split | Side | Triple F1 (exact) | Triple F1 (OSKGC, per text) | Triple F1 (strict, AEVS) | Typing F1 | Structural similarity | Anchor F1 | Schema conformance | Linking accuracy | Linking F1 | End-to-end linking F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | pipeline | test | all | 53.7 | 54.3 | 69.3 | 39.4 | 15.6 | 62.4 | 77.2 |  |  | 64.1 |
| Qwen3-8B | pipeline | test | in | 53.6 | 54.2 | 69.7 | 39.7 | 16.0 | 62.5 | 77.2 |  |  | 64.1 |
| Qwen3-8B | pipeline | test | out | 56.1 | 55.8 | 62.0 | 36.3 | 10.3 | 61.1 | 77.2 |  |  | 65.6 |
| Qwen3-8B-GO-KGC-sft-joint-epoch1 | pipeline | dev | all | 84.3 | 85.7 | 89.6 | 91.1 | 67.4 | 88.7 | 96.0 |  |  | 87.3 |
| Qwen3-8B-GO-KGC-sft-joint-epoch1 | pipeline | test | all | 85.0 | 85.5 | 89.4 | 90.6 | 65.4 | 83.8 | 95.1 |  |  | 86.8 |
| Qwen3-8B-GO-KGC-sft-joint-epoch1 | pipeline | test | in | 85.3 | 86.2 | 89.8 | 91.4 | 66.4 | 84.1 | 95.6 |  |  | 86.7 |
| Qwen3-8B-GO-KGC-sft-joint-epoch1 | pipeline | test | out | 73.2 | 72.3 | 78.1 | 79.3 | 49.8 | 79.4 | 88.1 |  |  | 86.3 |
| Qwen3-8B-GO-KGC-sft-joint-plus1-epoch1 | independent | dev | all | 90.8 | 92.3 | 95.7 | 95.9 | 89.5 | 92.4 | 98.2 | 95.5 | 96.2 |  |
| Qwen3-8B-GO-KGC-sft-joint-plus1-epoch1 | independent | test | all | 89.6 | 90.9 | 95.0 | 92.5 | 83.9 | 92.9 | 98.0 | 94.4 | 95.5 |  |
| Qwen3-8B-GO-KGC-sft-joint-plus1-epoch1 | pipeline | dev | all | 86.9 | 88.1 | 91.0 | 93.7 | 70.4 | 88.8 | 96.6 |  |  | 87.8 |
| Qwen3-8B-GO-KGC-sft-joint-plus1-epoch1 | pipeline | test | all | 86.0 | 86.5 | 89.9 | 91.6 | 66.3 | 83.8 | 95.8 |  |  | 86.6 |
| Qwen3-8B-GO-KGC-joint-gguf-Q8_0 | pipeline | test | all | 87.8 | 88.0 | 91.1 | 92.3 | 67.7 | 84.1 | 96.3 |  |  | 87.4 |
| Qwen3-8B-GO-KGC-joint-plus1-gguf-Q8_0 | pipeline | test | all | 86.1 | 86.7 | 89.8 | 91.5 | 66.3 | 83.9 | 95.8 |  |  | 86.6 |
| Qwen3-8B-GO-KGC-joint-gguf-Q6_K | pipeline | test | all | 88.0 | 88.3 | 91.3 | 92.8 | 68.6 | 84.0 | 96.3 |  |  | 87.3 |
| Qwen3-8B-GO-KGC-joint-plus1-gguf-Q6_K | pipeline | test | all | 86.3 | 86.9 | 90.2 | 91.5 | 67.0 | 83.7 | 96.1 |  |  | 86.4 |
| Qwen3-8B-GO-KGC-joint-gguf-Q4_K_M | pipeline | test | all | 87.5 | 88.2 | 90.9 | 92.0 | 67.1 | 83.9 | 96.5 |  |  | 87.2 |
| Qwen3-8B-GO-KGC-joint-plus1-gguf-Q4_K_M | pipeline | test | all | 85.2 | 85.7 | 89.5 | 91.3 | 65.9 | 83.3 | 95.9 |  |  | 86.5 |
| Qwen3-8B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | independent | test | in | 89.3 | 90.5 | 95.1 | 92.4 | 83.6 | 92.6 | 97.8 | 94.7 | 96.0 |  |
| Qwen3-8B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | independent | test | out | 71.4 | 75.3 | 83.9 | 73.6 | 55.6 | 86.0 | 89.8 | 96.4 | 89.6 |  |
| Qwen3-8B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | pipeline | test | all | 85.5 | 86.1 | 89.6 | 90.7 | 64.8 | 83.5 | 94.5 |  |  | 87.1 |
| Qwen3-8B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | pipeline | test | in | 86.3 | 87.2 | 90.3 | 91.7 | 66.2 | 83.8 | 95.1 |  |  | 87.2 |
| Qwen3-8B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | pipeline | test | out | 70.4 | 70.7 | 77.5 | 76.9 | 45.8 | 78.0 | 84.8 |  |  | 85.5 |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch1 | independent | dev | all | 91.4 | 93.0 | 96.1 | 96.7 | 90.9 | 92.7 | 98.4 | 94.6 | 95.7 |  |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch1 | independent | test | all | 90.0 | 91.5 | 95.4 | 92.5 | 84.1 | 93.2 | 98.1 | 93.5 | 94.9 |  |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch1 | pipeline | dev | all | 88.1 | 89.5 | 92.4 | 94.4 | 73.4 | 89.2 | 96.7 |  |  | 87.8 |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch1 | pipeline | test | all | 87.9 | 88.4 | 91.3 | 92.1 | 68.1 | 84.3 | 96.6 |  |  | 86.6 |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch2 | independent | dev | all | 93.0 | 94.2 | 96.7 | 97.5 | 92.5 | 93.2 | 98.9 | 97.2 | 97.5 |  |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch2 | independent | test | all | 91.1 | 92.2 | 96.1 | 93.4 | 85.3 | 93.6 | 98.2 | 95.9 | 96.4 |  |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch2 | pipeline | dev | all | 88.3 | 89.5 | 92.0 | 95.5 | 72.0 | 89.3 | 96.7 |  |  | 89.4 |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch2 | pipeline | test | all | 87.6 | 88.1 | 91.2 | 92.5 | 68.1 | 84.1 | 96.4 |  |  | 87.4 |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch3 | independent | dev | all | 93.4 | 94.3 | 96.8 | 97.3 | 92.7 | 92.8 | 98.5 | 97.5 | 97.5 |  |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch3 | independent | test | all | 91.3 | 92.4 | 95.8 | 93.3 | 85.3 | 93.0 | 98.4 | 96.2 | 96.4 |  |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch3 | pipeline | dev | all | 88.2 | 89.6 | 91.8 | 95.6 | 72.6 | 88.1 | 97.1 |  |  | 88.8 |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch3 | pipeline | test | all | 87.9 | 88.3 | 90.7 | 91.5 | 66.6 | 83.6 | 96.2 |  |  | 87.1 |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch4 | independent | dev | all | 93.1 | 94.3 | 96.7 | 97.5 | 92.5 | 93.0 | 98.2 | 97.5 | 97.5 |  |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch4 | independent | test | all | 91.6 | 92.8 | 96.1 | 93.3 | 85.5 | 93.3 | 98.4 | 96.2 | 96.4 |  |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch4 | pipeline | dev | all | 88.0 | 89.2 | 91.7 | 95.1 | 71.9 | 88.5 | 96.4 |  |  | 88.9 |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch4 | pipeline | test | all | 88.6 | 88.9 | 91.2 | 92.3 | 67.0 | 83.5 | 96.2 |  |  | 87.1 |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch5 | independent | dev | all | 92.7 | 94.0 | 96.5 | 97.4 | 92.4 | 92.8 | 98.3 | 97.4 | 97.3 |  |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch5 | independent | test | all | 91.4 | 92.4 | 96.0 | 93.2 | 85.3 | 93.2 | 98.3 | 96.1 | 96.3 |  |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch5 | pipeline | dev | all | 87.3 | 88.6 | 91.1 | 95.2 | 70.8 | 88.2 | 96.0 |  |  | 88.7 |
| Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch5 | pipeline | test | all | 87.6 | 88.1 | 90.5 | 91.7 | 66.5 | 83.3 | 95.6 |  |  | 86.9 |
| Qwen3-14B | pipeline | test | all | 55.8 | 53.9 | 71.1 | 50.2 | 25.3 | 65.6 | 82.5 |  |  | 66.5 |
| Qwen3-14B | pipeline | test | in | 55.8 | 54.1 | 71.5 | 50.1 | 26.1 | 65.9 | 82.7 |  |  | 66.9 |
| Qwen3-14B | pipeline | test | out | 55.8 | 51.1 | 63.1 | 50.9 | 14.4 | 61.1 | 78.1 |  |  | 57.7 |
| Qwen3-14B-GO-KGC-sft-joint-epoch1 | independent | test | in | 91.0 | 92.1 | 96.3 | 94.2 | 86.8 | 93.5 | 98.7 | 95.3 | 96.4 |  |
| Qwen3-14B-GO-KGC-sft-joint-epoch1 | independent | test | out | 75.5 | 78.5 | 86.8 | 81.8 | 58.0 | 87.7 | 96.4 | 97.5 | 90.2 |  |
| Qwen3-14B-GO-KGC-sft-joint-epoch1 | pipeline | test | all | 87.3 | 88.1 | 91.1 | 92.9 | 69.1 | 84.0 | 96.2 |  |  | 87.7 |
| Qwen3-14B-GO-KGC-sft-joint-epoch1 | pipeline | test | in | 87.9 | 89.2 | 91.6 | 93.8 | 70.7 | 84.3 | 96.4 |  |  | 87.6 |
| Qwen3-14B-GO-KGC-sft-joint-epoch1 | pipeline | test | out | 75.6 | 73.6 | 81.0 | 80.5 | 46.7 | 80.3 | 91.8 |  |  | 88.4 |
| Qwen3-14B-GO-KGC-joint-gguf-Q8_0 | pipeline | test | all | 87.3 | 88.1 | 91.3 | 92.8 | 69.4 | 83.9 | 96.0 |  |  | 87.6 |
| Qwen3-14B-GO-KGC-joint-gguf-Q6_K | pipeline | test | all | 87.0 | 88.0 | 90.9 | 92.6 | 69.0 | 84.0 | 95.9 |  |  | 87.5 |
| Qwen3-14B-GO-KGC-joint-gguf-Q4_K_M | pipeline | test | all | 87.0 | 87.3 | 90.8 | 92.4 | 68.8 | 84.2 | 96.2 |  |  | 87.1 |
| Qwen3-14B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | independent | test | in | 91.3 | 92.4 | 96.0 | 93.8 | 86.1 | 93.4 | 98.8 | 95.1 | 96.2 |  |
| Qwen3-14B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | independent | test | out | 79.3 | 81.2 | 87.5 | 75.3 | 51.3 | 88.5 | 94.2 | 96.0 | 89.3 |  |
| Qwen3-14B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | pipeline | test | all | 87.2 | 87.9 | 91.0 | 92.1 | 67.6 | 83.9 | 95.7 |  |  | 87.3 |
| Qwen3-14B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | pipeline | test | in | 87.6 | 88.6 | 91.4 | 93.0 | 69.4 | 84.2 | 96.1 |  |  | 87.3 |
| Qwen3-14B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | pipeline | test | out | 79.6 | 78.6 | 82.1 | 79.0 | 42.0 | 79.0 | 89.4 |  |  | 87.8 |
| Qwen3-32B | pipeline | test | all | 56.4 | 56.1 | 72.4 | 48.5 | 25.0 | 65.8 | 83.1 |  |  | 71.5 |
| Qwen3-32B | pipeline | test | in | 56.2 | 55.8 | 72.7 | 48.5 | 25.7 | 66.0 | 83.1 |  |  | 71.4 |
| Qwen3-32B | pipeline | test | out | 61.2 | 60.3 | 65.0 | 48.5 | 15.7 | 63.4 | 82.7 |  |  | 72.0 |
| Qwen3-32B-GO-KGC-sft-joint-epoch1 | independent | test | in | 91.5 | 92.4 | 96.2 | 93.5 | 85.7 | 93.8 | 98.7 | 94.8 | 95.9 |  |
| Qwen3-32B-GO-KGC-sft-joint-epoch1 | independent | test | out | 80.5 | 84.0 | 88.0 | 80.0 | 58.6 | 89.3 | 96.5 | 96.8 | 89.3 |  |
| Qwen3-32B-GO-KGC-sft-joint-epoch1 | pipeline | test | all | 88.0 | 88.7 | 91.4 | 92.7 | 68.8 | 84.1 | 96.5 |  |  | 87.9 |
| Qwen3-32B-GO-KGC-sft-joint-epoch1 | pipeline | test | in | 88.3 | 89.4 | 91.9 | 93.5 | 70.1 | 84.4 | 96.7 |  |  | 87.9 |
| Qwen3-32B-GO-KGC-sft-joint-epoch1 | pipeline | test | out | 81.1 | 80.0 | 82.1 | 80.6 | 50.9 | 79.1 | 93.4 |  |  | 87.3 |
| Qwen3-32B-GO-KGC-joint-gguf-Q8_0 | pipeline | test | all | 87.9 | 88.7 | 91.4 | 92.8 | 68.7 | 84.1 | 96.6 |  |  | 87.9 |
| Qwen3-32B-GO-KGC-joint-gguf-Q6_K | pipeline | test | all | 88.2 | 88.9 | 91.5 | 92.6 | 68.4 | 84.2 | 96.4 |  |  | 87.8 |
| Qwen3-32B-GO-KGC-joint-gguf-Q4_K_M | pipeline | test | all | 87.7 | 88.4 | 91.1 | 92.5 | 67.9 | 84.1 | 96.5 |  |  | 87.8 |
| Qwen3-32B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | independent | test | in | 90.8 | 91.8 | 96.0 | 94.5 | 86.2 | 93.6 | 98.1 | 95.4 | 96.2 |  |
| Qwen3-32B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | independent | test | out | 80.4 | 83.2 | 87.9 | 77.1 | 54.5 | 88.9 | 92.6 | 96.4 | 89.5 |  |
| Qwen3-32B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | pipeline | test | all | 87.4 | 88.7 | 91.0 | 93.1 | 68.0 | 84.2 | 95.6 |  |  | 87.8 |
| Qwen3-32B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | pipeline | test | in | 87.7 | 89.4 | 91.5 | 94.1 | 69.6 | 84.5 | 95.8 |  |  | 87.8 |
| Qwen3-32B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1 | pipeline | test | out | 80.0 | 79.0 | 81.6 | 79.7 | 45.8 | 78.0 | 91.8 |  |  | 87.4 |
| go-kgc | pipeline | test | all | 85.0 | 85.5 | 89.4 | 90.6 | 65.4 | 83.8 | 95.1 |  |  | 86.8 |
| go-kgc_Q8_0 | pipeline | test | all | 85.0 | 85.4 | 89.4 | 90.7 | 65.3 | 83.6 | 94.9 |  |  | 86.8 |
| gpt-6-luna | pipeline | test | in | 72.9 | 73.9 | 83.9 | 65.4 | 41.2 | 74.8 | 99.1 |  |  | 74.6 |
| gpt-6-luna | pipeline | test | out | 79.4 | 78.8 | 84.4 | 61.9 | 32.1 | 71.0 | 99.4 |  |  | 79.3 |
| gpt_luna_6 | pipeline | test | all | 73.2 | 74.2 | 83.9 | 65.2 | 40.5 | 74.6 | 99.1 |  |  | 74.9 |
