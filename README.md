# Research on Endoscopic Data Generation Using CycleGAN with Segmentation Supervision to Improve Polyp Segmentation

> **Structure-preserving CycleGAN (SP-CycleGAN) synthetic data for cross-domain polyp segmentation with U-Net and U-Net++ (`CVC-ClinicDB`** $\rightarrow$ **`Kvasir-SEG`).**
>
> *Vietnamese Thesis Title: Nghiên cứu phương pháp sinh dữ liệu nội soi bằng Cycle-GAN kết hợp giám sát phân đoạn nhằm cải thiện phân đoạn polyp.*

## Thesis & Presentation

- **Undergraduate Thesis (PDF):** [Read Full Thesis (`thesis/thesis_sp_cyclegan_polyp_segmentation.pdf`)](thesis/thesis_sp_cyclegan_polyp_segmentation.pdf)
- **Defense Slides (PPT):** [Download / View Slides (`thesis/defense_slides.pptx`)](thesis/defense_slides.pptx)

## 1. Overview & Motivation

Deep learning models for endoscopic polyp segmentation often suffer severe performance degradation under **domain shift**—when a model trained on one clinical center/imaging system (`CVC-ClinicDB`) is deployed on another (`Kvasir-SEG`) with different lighting, color tones, and endoscope hardware.

To address this without requiring manual pixel-level annotations in the target domain, this project implements a **Structure-Preserving CycleGAN (SP-CycleGAN)** pipeline:

1. **Unpaired Image-to-Image Translation with Segmentation Supervision:** Translates source-domain images (`CVC-ClinicDB`) into the target-domain visual style (`Kvasir-SEG`) while enforcing a segmentation supervision loss ($\lambda_{\text{seg}} = 5$) via a frozen segmentation network (trained in Stage 1) directly on the generated images $G(x)$. This preserves exact polyp boundaries and anatomical structures so original ground-truth masks remain valid.

2. **Controlled Cross-Domain Evaluation:** Evaluates both **U-Net** and **U-Net++** across two scenarios:

   * **Scenario 1 (Baseline):** Trained solely on real `CVC-ClinicDB` images.

   * **Scenario 2 (Mixed Real + Synthetic):** Trained on real `CVC-ClinicDB` combined with SP-CycleGAN synthetic Kvasir-style images at three data scales ($N \in \{122, 244, 488\}$).

3. **Deep Supervision (DS) Ablation on U-Net++:** Systematically investigates equal-weighted Deep Supervision (inferring on the 4th branch $L^4$ as in the original UNet++ paper) versus 5 weighted Deep Supervision loss configurations (`Weighted DS Loss 1–5`).

> **Note on Reproducibility & Evidence Integrity:** All Jupyter Notebooks in `src/` retain their **original, unmodified execution outputs** (training logs, metrics, and inline visualizations) as verifiable experimental evidence matching the thesis.

## 2. Visual Evidence

### SP-CycleGAN Training Convergence & Structure Preservation

| Training Convergence Dashboard ($\lambda_{\text{seg}} = 5$) | Structure Preservation Check (`CVC` $\rightarrow$ `Kvasir-style`) | 
| ----- | ----- | 
|  |  | 

## 3. Key Quantitative Highlights

Adding SP-CycleGAN synthetic data (`Scenario 2`) substantially boosts zero-shot cross-domain generalization on **Kvasir-SEG (Full)** while maintaining strong in-domain performance on **CVC-ClinicDB (Test)**:

| Architecture | Scenario | Cross-Domain `Kvasir-SEG` Dice | Gain ($\Delta$ Dice) | Full Metrics Log | 
| ----- | ----- | ----- | ----- | ----- | 
| **U-Net** | Scenario 1 (Baseline – Real Only) | `0.5206` | — | [`test_results.json`](results/Unet/Scenario1-Unet_CVCdataset/test_results.json) | 
| **U-Net** | Scenario 2 (Best Mix – Real + Synthetic) | **`0.6156`** | **`+0.0950`** | [`final_results_s1_vs_s2.json`](results/Unet/Scenario2-Unet_CVCdataset_mix/checkpoints-N488/final_results_s1_vs_s2.json) | 
| **U-Net++** | Scenario 1 (Baseline – Real Only) | `0.5584` | — | [`test_results.json`](results/UnetPlusPlus/Scenario1-UnetPlusPlus_CVCdataset/test_results.json) | 
| **U-Net++** | Scenario 2 (Best Weighted DS Mix) | **`0.6421`** | **`+0.0837`** | [`final_results_s1_vs_s2.json`](results/UnetPlusPlus/Scenario2-UnetPlusPlus_CVCdataset_mix/checkpoints_DSweightedLoss5_N488/final_results_s1_vs_s2.json) | 

*Complete per-experiment metrics (Dice, IoU, Precision, Recall, epoch histories, and polyp-size breakdowns) are stored in the JSON/PNG artifacts under `results/`.*

## 4. Experiment Process (Thesis-to-Artifact Mapping)

| Stage / Experiment | Configuration Description | Notebook (`src/`) | Results Directory (`results/`) | 
| ----- | ----- | ----- | ----- | 
| **Stage 1: U-Net — Scenario 1** | Baseline trained on real `CVC-ClinicDB` only (also used as the frozen segmentation supervisor $S$ for SP-CycleGAN) | [`Unet_CVCdataset.ipynb`](src/UNet/Unet_CVCdataset.ipynb) | `results/Unet/Scenario1-Unet_CVCdataset/` | 
| **Stage 2: SP-CycleGAN** | Train SP-CycleGAN ($\lambda_{\text{seg}} = 5$, 200 epochs) & generate Kvasir-style images ($N \in \{122, 244, 488\}$) | [`SP_CycleGAN.ipynb`](src/SP_CycleGAN/SP_CycleGAN.ipynb) | `results/SP_CycleGAN/checkpoint-SP_CycleGAN/`  `results/SP_CycleGAN/fake_data_output/` *(Release)* | 
| **Stage 3: U-Net — Scenario 2** | Mixed training: real `CVC-ClinicDB` + synthetic ($N = 122, 244, 488$) | [`Unet_CVCdataset_mix.ipynb`](src/UNet/Unet_CVCdataset_mix.ipynb) | `results/Unet/Scenario2-Unet_CVCdataset_mix/checkpoints-N{122,244,488}/` | 
| **Stage 4: U-Net++ — Scenario 1** | Baseline trained on real `CVC-ClinicDB` only | [`UnetPlusPlus_CVCdataset.ipynb`](src/UNet++/UnetPlusPlus_CVCdataset.ipynb) | `results/UnetPlusPlus/Scenario1-UnetPlusPlus_CVCdataset/` | 
| **Stage 5: U-Net++ — Scenario 2 (Equal-Weighted DS)** | Mix $N=488$, equal-weighted Deep Supervision across branches, inference on the 4th branch ($L^4$) | [`UnetPlusPlus_CVCds_mix_equalWeighted_DS_Loss.ipynb`](src/UNet++/UnetPlusPlus_CVCds_mix_equalWeighted_DS_Loss.ipynb) | `results/UnetPlusPlus/Scenario2-UnetPlusPlus_CVCdataset_mix/checkpoints_DSequalWeightedLoss_N488/` | 
| **Stage 6: U-Net++ — Scenario 2 (Weighted DS 1–4)** | Mix $N=488$, ablation across 4 Deep Supervision weighting schemes | [`UnetPlusPlus_CVCds_mix_Weighted_DS_Loss{1..4}.ipynb`](src/UNet++/UnetPlusPlus_CVCds_mix_Weighted_DS_Loss1.ipynb) | `results/UnetPlusPlus/Scenario2-UnetPlusPlus_CVCdataset_mix/checkpoints_DSweightedLoss{1..4}_N488/` | 
| **Stage 7: U-Net++ — Scenario 2 (Weighted DS 5)** | Optimal Deep Supervision weighting evaluated across $N = 122, 244, 488$ | [`UnetPlusPlus_CVCds_mix_Weighted_DS_Loss5.ipynb`](src/UNet++/UnetPlusPlus_CVCds_mix_Weighted_DS_Loss5.ipynb) | `results/UnetPlusPlus/Scenario2-UnetPlusPlus_CVCdataset_mix/checkpoints_DSweightedLoss5_N{122,244,488}/` | 

**Deterministic Split Manifests (Anti-Data-Leakage):**

* `src/UNet/dataset_splits.json`

* `src/UNet++/scenario2_splits.json`

## 5. Datasets

Raw medical images are **not redistributed** in this repository to respect original dataset licenses. Please download them from their official sources or Kaggle mirrors:

1. **CVC-ClinicDB** (Source Domain — 612 colonoscopy frames):

   * Official Page (Grand Challenge): <https://polyp.grand-challenge.org/CVCClinicDB/>

   * Kaggle Mirror: <https://www.kaggle.com/datasets/balraj98/cvcclinicdb>

2. **Kvasir-SEG** (Target Domain — 1,000 polyp images):

   * Official Page (SimulaMet): <https://datasets.simula.no/kvasir-seg/>

   * Kaggle Mirror: <https://www.kaggle.com/datasets/debeshjha1/kvasirseg>

## 6. Pretrained Checkpoints & Synthetic Data (GitHub Releases)

To keep the Git repository lightweight and fast to clone, all **14 model checkpoints (`*.pth`)** and **854 synthetic images (`results/SP_CycleGAN/fake_data_output/`)** are excluded from Git and hosted under **GitHub Releases**:

👉 [**Download Weights & Synthetic Data from Releases (`v1.0.0`)**](../../releases)

| Release Archive | Contents | Target Directory After Extraction | 
| ----- | ----- | ----- | 
| `weights_sp_cyclegan.zip` | `epoch_0200.pth` | `results/SP_CycleGAN/checkpoint-SP_CycleGAN/` | 
| `weights_unet.zip` | 4 `best_model.pth` files (S1, S2 N122/N244/N488) | `results/Unet/` | 
| `weights_unetpp.zip` | 9 `best_model.pth` files (S1, Equal DS, Weighted DS 1–5) | `results/UnetPlusPlus/` | 
| `fake_data_output.zip` | 854 synthetic PNGs (`N122`, `N244`, `N488`) | `results/SP_CycleGAN/fake_data_output/` | 

## 7. Repository Structure

```
sp-cyclegan-polyp-segmentation/
├── .gitignore                                # Excludes *.pth, fake_data_output/, and raw datasets
├── LICENSE                                   # MIT License
├── README.md
├── src/
│   ├── SP_CycleGAN/
│   │   └── SP_CycleGAN.ipynb
│   ├── UNet/
│   │   ├── dataset_splits.json
│   │   ├── Unet_CVCdataset.ipynb
│   │   └── Unet_CVCdataset_mix.ipynb
│   └── UNet++/
│       ├── scenario2_splits.json
│       ├── UnetPlusPlus_CVCdataset.ipynb
│       ├── UnetPlusPlus_CVCds_mix_equalWeighted_DS_Loss.ipynb
│       └── UnetPlusPlus_CVCds_mix_Weighted_DS_Loss{1..5}.ipynb
└── results/                                  # JSON metrics, CSV logs, and PNG plots (no .pth files)
    ├── SP_CycleGAN/
    │   └── checkpoint-SP_CycleGAN/
    ├── Unet/
    │   ├── Scenario1-Unet_CVCdataset/
    │   └── Scenario2-Unet_CVCdataset_mix/
    └── UnetPlusPlus/
        ├── Scenario1-UnetPlusPlus_CVCdataset/
        └── Scenario2-UnetPlusPlus_CVCdataset_mix/

```

## 8. Acknowledgements, Disclaimer & Citation

* **Institution:** Department of Physics and Computer Science, University of Science, Vietnam National University Ho Chi Minh City (VNU-HCM).

* **Thesis Advisor:** M.Sc. Nguyễn Anh Thư.

* **Medical Research Disclaimer:** All models, weights, and synthetic images in this repository are strictly for **academic and non-commercial research purposes** and are **not intended for clinical diagnosis**.

### References

* **CVC-ClinicDB:** Bernal, J., Sánchez, F. J., Fernández-Esparrach, G., Gil, D., Rodríguez, C., & Vilariño, F. (2015). *WM-DOVA maps for accurate polyp highlighting in colonoscopy: Validation vs. saliency maps from physicians*. Computerized Medical Imaging and Graphics, 43, 99–111.

* **Kvasir-SEG:** Jha, D., Smedsrud, P. H., Riegler, M. A., Halvorsen, P., de Lange, T., Johansen, D., & Johansen, H. D. (2020). *Kvasir-SEG: A Segmented Polyp Dataset*. International Conference on Multimedia Modeling (MMM), 451–462.

* **U-Net:** Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. International Conference on Medical Image Computing and Computer-Assisted Intervention (MICCAI), 234–241.

* **UNet++:** Zhou, Z., Rahman Siddiquee, M. M., Tajbakhsh, N., & Liang, J. (2018). *UNet++: A Nested U-Net Architecture for Medical Image Segmentation*. DLMIA / ML-CDS.

* **CycleGAN:** Zhu, J.-Y., Park, T., Isola, P., & Efros, A. A. (2017). *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks*. IEEE International Conference on Computer Vision (ICCV), 2223–2232.

* **Structure-Preserving CycleGAN (SP-CycleGAN):** Iacono, P., & Khan, N. (2023). *Structure Preserving Cycle-GAN for Unsupervised Medical Image Domain Adaptation*. arXiv preprint arXiv:2304.09164.

### License

This project is licensed under the **MIT License** — see the [LICENSE](./LICENSE) file for details.