# DeepSpot2Cell: Predicting Virtual Single-Cell Spatial Transcriptomics from H&E images using Spot-Level Supervision

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-2025.09.23.678121-blue)](https://www.biorxiv.org/content/10.1101/2025.09.23.678121v1)

**Authors**: Kalin Nonchev*, Glib Manaiev*, Viktor Hendrik Koelzer+, Gunnar Rätsch+

The preprint is available [here](https://www.biorxiv.org/content/10.1101/2025.09.23.678121v1).

![deepspot2cell](figures/architecture.jpg)

**DeepSpot2Cell predicts virtual single-cell spatial transcriptomics as follows:** (1) During training, the model takes as input (i) the cropped cell tile defined by the segmentation mask, (ii) the full spot tile covering containing the cell (55μm), and (iii) the neighboring spot tile(s). All tiles are first processed through a pathology foundation model (PFM) before being used to train the model to regress spot-level gene expression; (2) During inference, the model takes as input only the cell tile of interest along with (ii) and (iii), again after PFM processing and predicts the virtual transcriptomic profile at the cell level.

## News

  - [09.2026] Introducing [Aurora](https://www.auroraomics.org) - a no-code platform for virtual spatial transcriptomics from H&E images. Aurora makes virtual spatial transcriptomics accessible without requiring users to have their own GPUs, with a fully automated workflow designed to ensure that spatial transcriptomics predictions are performed correctly. Try the interactive [Aurora demo](https://www.auroraomics.org/demo).
- [06.2026] Meet the next generation of DeepSpot: [DeepSpot-M: a multimodal foundation model for transcriptome-wide virtual spatial transcriptomics from histology](https://www.medrxiv.org/content/10.64898/2026.06.19.26356060v1). [Code.](https://github.com/ratschlab/DeepSpotM)
- [01.2026] Invited talk at 10x Genomics Single Cell & Spatial Discovery Symposium, Boris Laukas, 2026, Bern, Switzerland
- [12.2025] Contributed talk at [NeurIPS 2025 Workshop on Multi-modal Foundation Models and Large Language Models for Life Sciences](https://nips2025fm4ls.github.io/), 2025, San Diego, USA
- [10.2025] DeepSpot2Cell: Predicting Virtual Single-Cell Spatial Transcriptomics from H&E images using Spot-Level Supervision at NeurIPS 2025 Imageomics.

## Setup

```bash
conda env create -f environment.yaml
conda activate deepspot2cell
pip install -e .
```

## Getting Started

You can follow the three-part tutorial notebook series to get started with DeepSpot2Cell:


- [Preprocessing tutorial](tutorials/GettingStartedWithDeepSpot2Cell_1_preprocessing.ipynb)

- [Training tutorial](tutorials/GettingStartedWithDeepSpot2Cell_2_training.ipynb)

- [Inference tutorial](tutorials/GettingStartedWithDeepSpot2Cell_3_inference.ipynb)

## Pathology Foundation Models

DeepSpot2Cell can be used with different pathology foundation models. The ones it was tested with can be found at their respective Hugging Face pages:

[UNI weights](https://huggingface.co/MahmoodLab/UNI)

[Hoptimus0 weights](https://huggingface.co/bioptimus/H-optimus-0)

[Phikon v2 weights](https://huggingface.co/owkin/phikon-v2)

Please adjust the model paths in your config files accordingly.

## HEST-1k Dataset

The HEST-1k dataset and its documentation can be found [here](https://huggingface.co/datasets/MahmoodLab/hest).

Please adjust the paths in your config files accordingly.

## Papers Citing DeepSpot2Cell

<!-- CITATIONS:START -->
1. Jia-Rui Ouyang, Yi-Hang Gao, Cheng Jin, Yi-Hui Wang, Ying-Xue Xu, Li Liang, Feng-Tao Zhou, Zhi-Yuan Cai, and Hao Chen "A noise-corrected metric for evaluating spatial transcriptomics predicted from histology." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.11.24.768840)
2. Kalin Nonchev, Yunsu Jang, Stellor Nlandu Khodo, Viktor Hendrik Koelzer, Gunnar Rätsch, and Matthias B. Moor "Virtual spatial transcriptomics links kidney histopathology to disease-associated molecular programs." *medRxiv* (2026). [DOI](https://doi.org/10.64898/2026.11.17.26368273)
3. Le-Yang Tao, Xuan Gong, Lu-Yuan Xie, A. Beniwal, Yu-Qi Tan, and Kun-Hsing Yu "SCOPE: Single-Cell Omics Prediction from Histology via RNA-Protein Prior Enhancement." *arXiv* (2026). [DOI](https://doi.org/10.48550/arxiv.2611.24104)
4. Xi Li, Ya-Qi Hu, Zi-Heng Duan, Chao-Yang Wang, and Jing Zhang "STMoE: Multi-Scale Mixture-of-Experts for Single-Cell Gene Expression Prediction from Histology." *Proceedings of the 35th ACM International Conference on Information and Knowledge Management* (2026). [DOI](https://doi.org/10.1145/3799682.3841080)
5. Zi-Jun Gao, Yi-Jiang Chen, Xiang-De Luo, and Pheng-Ann Heng "CellPlex: Benchmarking Single-Cell Spatial Proteomics Prediction from H&E." *arXiv* (2026). [DOI](https://doi.org/10.48550/arxiv.2611.02506)
6. Miguel Andrade, José A. Almeida, Carlos Santiago, and Catarina Barata "From WSIs to Bulk, Spatial and Single-Cell Transcriptomics via Multi-Scale Graph Neural Networks." *arXiv* (2026). [DOI](https://doi.org/10.48550/arxiv.2610.41692)
7. Thomas Batique, Kalin Nonchev, V. Koelzer, and G. Rätsch "Probabilistic uncertainty in virtual spatial transcriptomics from histology is largely redundant with the predicted mean." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.10.23.760875)
8. Zi-Jun Gao, Chun-Bin Gu, Jin-Xi Xiang, Xiang-De Luo, and Pheng-Ann Heng "Towards Scalable Context-Aware Single-Cell Spatial Transcriptomics Prediction from Histology Images." *arXiv.org* (2026). [DOI](https://doi.org/10.48550/arXiv.2609.36429)
9. Li-Ying Chen, Zhong-Min Zhang, B. Wang, Wen-Le Ren, Hong-Ke Peng, Shi-Hong Lu, Meng-Yuan Xu, Yun-He Zhou, Xiong-Jian Luo, Tong Ye, Qi Zhu, Feng Yan, and Lu-Yi Tian "MINT infers the latent single-cell spatial transcriptome from paired histology." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.09.16.751717)
10. Xin Luo, Yi-Cheng Tao, Hao-Xuan Zeng, Su-Yuan Wang, Chen-Zi Ouyang, Meiqing Zhu, Kai Liu, Shui-Bing Chen, and Jie Liu "VOICE: A Vision-Omics Foundation Model Integrating Direct and Retrieval-Based Prediction of In-situ Single-Cell Gene Expression." *arXiv.org* (2026). [DOI](https://doi.org/10.48550/arXiv.2608.08366)
11. Ning-Hui Hao, Bo-Shen Yan, Dong Li, Xin-Tao Wu, Chen Zhao, and Gui-Hong Wan "AI for Precision Medicine: Histopathology-centered Computational Analysis of Spatial Omics: Integration, Mapping, and Foundation Models." *Knowledge Discovery and Data Mining* (2026). [DOI](https://doi.org/10.1145/3770855.3816454)
12. Hyun-jong Jang, Kwangil Yim, and Sung-Hak Lee "Artificial Intelligence for Molecular Biomarker Identification in Gastrointestinal and Hepatobiliary Cancers." *International Journal of Molecular Sciences* (2026). [DOI](https://doi.org/10.3390/ijms27156969)
13. Ning-Hui Hao, Xin-Xing Yang, Bo-Shen Yan, Dong Li, Jun-Zhou Huang, Xin-Tao Wu, E. S. Ruiz, Arlene M. Ruiz de Luzuriaga, Chen Zhao, and Gui-Hong Wan "Histopathology-centered computational evolution of spatial omics: integration, mapping, and foundation models." *Briefings in Bioinformatics* (2026). [DOI](https://doi.org/10.1093/bib/bbag387)
14. Ning-Hui Hao, Xinxing Yang, Bo-Shen Yan, Dong Li, Jun-Zhou Huang, Xin-Tao Wu, E. S. Ruiz, A. R. D. de Luzuriaga, Chen Zhao, and Gui-Hong Wan "Histopathology-centered Computational Evolution of Spatial Omics: Integration, Mapping, and Foundation Models." *arXiv.org* (2026). [DOI](https://www.semanticscholar.org/paper/ab1a5c1f63e9af7d8a5576f25debcb69f3b3021a)
<!-- CITATIONS:END -->

*This list is automatically updated weekly via [GitHub Actions](.github/workflows/update-citations.yml) using the [Semantic Scholar](https://www.semanticscholar.org/), [OpenAlex](https://openalex.org/) and [OpenCitations](https://opencitations.net/) APIs.*

## Related Projects

- [DeepSpot-M](https://github.com/ratschlab/DeepSpotM) — Multimodal foundation model for transcriptome-wide virtual spatial transcriptomics from H&E images. Represents genes as queryable embeddings, so it spans the protein-coding transcriptome including genes unseen during training.
- [DeepSpot](https://github.com/ratschlab/DeepSpot) — Predicts spatial transcriptomics from H&E images at spot-level (Visium) and single-cell (Xenium) resolution. Includes 8 TB of predicted TCGA data.
- [AESTETIK](https://github.com/ratschlab/aestetik) — AutoEncoder for learning multi-modal spatial transcriptomics representations.

## Citation

If you found our work useful, please cite:

```bibtex
@article{nonchev2025deepspot2cell,
  title={DeepSpot2Cell: Predicting Virtual Single-Cell Spatial Transcriptomics from H\&E images using Spot-Level Supervision},
  author={Nonchev, Kalin and Manaiev, Glib and Koelzer, Viktor H and R{\"a}tsch, Gunnar},
  journal={bioRxiv},
  pages={2025--09},
  year={2025},
  publisher={Cold Spring Harbor Laboratory}
}
```


#### NB: Computational data analysis was performed at Leonhard Med (https://sis.id.ethz.ch/services/sensitiveresearchdata/) secure trusted research environment at ETH Zurich.

