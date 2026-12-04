# Breast Tumor Classification on BreakHis
 
CSCI 6379 Intro to Deep Learning, Fall 2026 · Group 13
 
Oscar Juarez · Adrian Ramos · Gabriel Herrera-Arteaga
 
## Overview
 
Deep learning models are often reported to classify breast tumor biopsy images with over 90% accuracy. We test how well that holds up under realistic conditions on the BreakHis dataset. We compare a small CNN with a large one, handle the class imbalance, and evaluate only on patients the model has never seen. We then try to close the gap for the small model with knowledge distillation and stain augmentation, and compare our results with published BreakHis work.
 
## Research questions
 
| | Question | What we compare | Metrics |
|:--|:--|:--|:--|
| RQ1 | Does a small CNN match a large one? | MobileNetV2 vs ResNet-50 on the same patient split | Balanced accuracy, AUROC, CPU time per image |
| RQ2 | Does handling class imbalance help catch benign tumors? | Plain loss vs class-weighted loss vs oversampling | Benign recall, macro F1 |
| RQ3 | How much does a random image split inflate results? | Image-level split vs patient-level split | Gap in accuracy and macro F1 |
| RQ4 | Can we make the small model better? | MobileNetV2 with stain augmentation and distillation from ResNet-50 | All of the above, plus published results |
 
## Data
 
BreakHis v1 has 7,909 microscope images from 82 patients at 40X, 100X, 200X and 400X. Each image is labeled benign or malignant. The patient ID is read from each file name, so the default split keeps every patient in exactly one of train, validation or test, at roughly 70, 15 and 15 percent of patients.
 
The images are not stored in this repo. Download them from Kaggle in Colab or locally:
 
```python
import kagglehub
DATA_DIR = kagglehub.dataset_download("kurshidbasheer/breakhisbreast-cancer-histopathological-images")
```
 
If the download includes the official `Folds.csv`, add `--fold 1` through `--fold 5` to train on the original authors' patient-level folds. That makes our numbers directly comparable with published results.
 
## Getting started
 
The easiest way to run everything is the Colab notebook in `notebooks/colab_quickstart.ipynb`. Open it in Colab, switch the runtime to GPU and run the cells in order. It clones this repo, downloads the data, checks the split and runs a short sanity test.
 
To run locally instead:
 
```bash
pip install -r requirements.txt
python train.py --data-dir /path/to/BreaKHis --model mobilenet_v2 --run-name e1_mobilenet_s0
```
 
Every run saves its settings and test metrics to `results/<run-name>.json` and its best model to `checkpoints/<run-name>.pt`. Checkpoints are too large for git and stay local.
 
## Experiments
 
| Run | Question | Command flags |
|:--|:--|:--|
| e1_mobilenet | RQ1 | `--model mobilenet_v2` |
| e2_resnet50 | RQ1 | `--model resnet50` |
| e3_weighted | RQ2 | `--model mobilenet_v2 --loss weighted` |
| e4_oversample | RQ2 | `--model mobilenet_v2 --sampler oversample` |
| e5_image_split | RQ3 | `--model mobilenet_v2 --split image` |
| e6_stain | RQ4 | `--model mobilenet_v2 --stain-aug` |
| e7_distill | RQ4 | `--model mobilenet_v2 --teacher checkpoints/e2_resnet50_s0.pt` |
| e8_distill_stain | RQ4 | `--model mobilenet_v2 --teacher checkpoints/e2_resnet50_s0.pt --stain-aug` |
 
Run all of them for three seeds with:
 
```bash
bash scripts/run_experiments.sh /path/to/BreaKHis 15
```
 
Then build the results table:
 
```bash
python collect_results.py
```
 
This writes `results/summary.md` and `results/summary.csv`, with the mean and standard deviation across seeds.
 
## Extra analysis
 
`evaluate.py` runs on saved checkpoints without retraining. It rebuilds each run's exact test split and reports balanced accuracy at each magnification, confusion counts, optional test-time augmentation and Grad-CAM heatmaps that show which parts of an image drove each prediction.
 
```bash
python evaluate.py --data-dir /path/to/BreaKHis --ckpt-dir checkpoints --out-dir eval \
    --runs e1_mobilenet_s0 e2_resnet50_s0 e6_stain_s0 --gradcam e1_mobilenet_s0 e6_stain_s0 --tta
```
 
## Repo layout
 
```
breakhis/
  data.py        file indexing, patient-level splits, stain augmentation, dataset
  models.py      MobileNetV2, ResNet-50 and EfficientNet-B0 with a 2-class head
  metrics.py     image-level and patient-level metrics
train.py         trains and evaluates one experiment
collect_results.py   builds the results table
evaluate.py      per-magnification results, confusion counts, TTA and Grad-CAM
scripts/run_experiments.sh   runs every experiment
notebooks/colab_quickstart.ipynb   Colab setup and first run
results/         one JSON file per run, committed to the repo
```
 
## Results
 
Test results on the 13 unseen test patients, one run per experiment with seed 0. E5 uses a random image split, so its test patients also appear in training.
 
| Run | Model | Params | CPU ms/image | Balanced acc. | AUROC | Benign recall | Macro F1 |
|:--|:--|--:|--:|--:|--:|--:|--:|
| e1_mobilenet | MobileNetV2 | 2.2M | 15.5 | 0.925 | 0.982 | 0.965 | 0.881 |
| e2_resnet50 | ResNet-50 | 23.5M | 36.2 | 0.936 | 0.985 | 0.947 | 0.909 |
| e3_weighted | MobileNetV2 | 2.2M | 17.6 | 0.855 | 0.935 | 0.894 | 0.801 |
| e4_oversample | MobileNetV2 | 2.2M | 15.7 | 0.888 | 0.975 | 0.988 | 0.810 |
| e5_image_split | MobileNetV2 | 2.2M | 15.6 | 0.985 | 0.998 | 0.984 | 0.982 |
| **e6_stain** | MobileNetV2 | 2.2M | 15.0 | **0.950** | **0.989** | 0.982 | 0.915 |
| e7_distill | MobileNetV2 | 2.2M | 17.3 | 0.939 | 0.985 | 0.953 | 0.912 |
| e8_distill_stain | MobileNetV2 | 2.2M | 15.7 | 0.949 | 0.989 | 0.971 | 0.919 |
 
Main findings:
 
- **RQ1:** MobileNetV2 is only about 1 point behind ResNet-50, with a tenth of the parameters and less than half the CPU time.
- **RQ2:** Class-weighted loss and oversampling both made the model worse. The baseline was already balanced.
- **RQ3:** A random image split inflates balanced accuracy from 92.5% to 98.5%, because the same patients appear in training and test.
- **RQ4:** Stain augmentation alone gives the best model, 95.0%, ahead of ResNet-50. Distillation alone matches ResNet-50, and combining the two adds nothing.
 
## Comparison with prior work
 
| Work | Method | Split | Reported result |
|:--|:--|:--|:--|
| Spanhol et al., 2016 | Hand-crafted texture features | Patient-level | 80 to 85% accuracy |
| Han et al., 2017 | Class structure-based deep CNN | Eight-subtype task | 93.2% average accuracy |
| Ours, e6 | MobileNetV2 with stain augmentation | Patient-level | 95.0% balanced accuracy, 94.6% patient recognition rate |
 
## References
 
- Fahim et al., 2025. Artificial intelligence in healthcare and medicine: clinical applications, therapeutic advances, and future perspectives. European Journal of Medical Research.
- Spanhol et al., 2016. A Dataset for Breast Cancer Histopathological Image Classification. IEEE Transactions on Biomedical Engineering.
- Han et al., 2017. Breast Cancer Multi-classification from Histopathological Images with Structured Deep Learning Model. Scientific Reports.
- Sandler et al., 2018. MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR.
- He and Garcia, 2009. Learning from Imbalanced Data. IEEE Transactions on Knowledge and Data Engineering.
- Hinton et al., 2015. Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
- Tellez et al., 2018. Whole-slide mitosis detection in H&E breast histology using PHH3 as a reference to train distilled stain-invariant convolutional networks. IEEE Transactions on Medical Imaging.
 
