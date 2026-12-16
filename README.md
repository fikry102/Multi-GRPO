<h1 align="center">Multi-GRPO: Multi-Group Advantage Estimation via Step-Wise and Reward-Wise Grouping for Text-to-Image Alignment</h1>

<div align="center">
  <a href='https://arxiv.org/abs/2512.00743'>
    <img src='https://img.shields.io/badge/Multi--GRPO%20ArXiv-2512.00743-red?logo=arxiv'>
  </a>
</div>

### Journal version

**November 26, 2026.** We submitted the revised Multi-GRPO manuscript to *Pattern Recognition*. The abstract and method overview below follow the journal manuscript. Its terms *step-wise grouping* and *reward-wise grouping* describe the tree-based advantage estimation and reward-based grouping, respectively, in the [original arXiv preprint](https://arxiv.org/abs/2512.00743).

### Dataset Release

🎉 On **December 23, 2025**, we released **OCR-Color-10**, a visual text rendering dataset with explicit color constraints for multi-objective text-to-image reinforcement learning. The dataset files are included in this repository:

- [Training split](dataset/OCR-Color-10/train_ocr_with_color.csv)
- [Test split](dataset/OCR-Color-10/test_ocr_with_color.csv)
- [Qualitative comparison subset](dataset/OCR-Color-10/qualitative_comparison_test_subset.csv) (prompts used for qualitative comparison figures)

The dataset is used to evaluate whether a model can simultaneously satisfy text-content and color constraints while maintaining aesthetic quality.

### arXiv Release

🎉 Our paper was first posted to arXiv on **November 30, 2025**: [arXiv:2512.00743](https://arxiv.org/abs/2512.00743).

### CVPR 2026 Submission

On **November 14, 2025**, we completed our submission of Multi-GRPO to CVPR 2026.

---

### 🧠 Abstract

Group Relative Policy Optimization (GRPO) has recently been applied to text-to-image alignment. Standard GRPO-based formulations assign the same trajectory-level advantage derived from terminal rewards to all denoising transitions within each trajectory, resulting in a shared credit assignment issue. In multi-reward training, combining rewards before normalization can distort each reward's intended contribution.

To address these issues, we propose Multi-GRPO, a multi-group advantage estimation framework that applies GRPO-style normalization to finer-grained groups. Step-wise grouping branches each active path at selected early denoising steps. For each segment, we average the rewards of each path's descendant leaves and normalize these averages across active paths, yielding one advantage per path shared by its transitions. Our derivation shows that, compared with a single continuation, averaging leaf rewards reduces the mean squared error of return estimates by the expected within-subtree reward variance.

In multi-reward alignment, reward-wise grouping normalizes rewards independently and combines their advantages using the chosen weights. Our analysis shows that mixing equally weighted rewards before normalization gives greater effective weight to rewards with larger within-group standard deviations.

We also introduce *OCR-Color-10*, a visual text-rendering benchmark with explicit color constraints. On *PickScore-25k*, step-wise grouping achieves a PickScore of 24.24, compared with 23.65 for Flow-GRPO. On *OCR-Color-10*, Multi-GRPO achieves 0.9840, 0.9549, and 0.9147 for text–color consistency, OCR accuracy, and the PickScore reward, respectively, compared with 0.9471, 0.9428, and 0.8689 for Flow-GRPO.

### Method

[![Overview of step-wise and reward-wise grouping](assets/method_overview.png)](assets/method_overview.pdf)

**Step-wise grouping (left).** Branching at selected early denoising steps produces multiple continuations of a shared prefix. For each active path, we average the terminal rewards of its descendant leaves. We normalize these returns across active paths for the same prompt at the same denoising step. Each path shares its advantage across the transitions in that segment.

**Reward-wise grouping (right).** We compute an advantage separately for each reward, then take their weighted sum. With tree-structured rollouts, each reward uses the step-wise calculation above.

### Train Multi-GRPO

Run from the repository root after installing the package with `pip install -e .`. The SD3.5-M reward pipeline also requires PaddlePaddle, `paddleocr==2.9.1`, `python-Levenshtein`, and `microsoft/git-large-vqav2` (see the OCR and VQA setup below). Both recipes require access to the base model weights.

```bash
# FLUX.1-Dev on PickScore-25k
accelerate launch --config_file scripts/accelerate_configs/deepspeed_zero2.yaml --num_processes 8 scripts/train_flux_tree.py --config config/multi_grpo.py:pickscore

# SD3.5-M on OCR-Color-10
accelerate launch --config_file scripts/accelerate_configs/deepspeed_zero2.yaml --num_processes 8 scripts/train_sd3_m_grpo.py --config config/multi_grpo.py:ocr_color
```

Each rollout batch uses one prompt shared across 8 GPUs, with 1 initial path per GPU. Each path branches into 3 at update 2, then each child branches into 2 at update 4. The SD3.5-M recipe combines the OCR, color, and PickScore advantages with unit weights. The [training configurations](config/multi_grpo.py) specify both datasets, model IDs, and checkpoint directories. Set `branches = ()` for independent rollouts. With SD3.5-M, setting `reward_wise_grouping = False` mixes the rewards before normalization.

#### Environment Set Up

```bash
git clone https://github.com/fikry102/Multi-GRPO.git
cd Multi-GRPO
conda create -n flow_grpo python=3.10.16
pip install -e .
```

#### Model Download

To avoid redundant downloads and potential storage waste during multi-GPU training, please pre-download the required models in advance.

**Backbone models**
* **SD3.5-M (OCR-Color-10)**: `stabilityai/stable-diffusion-3.5-medium`
* **FLUX.1-Dev (PickScore-25k)**: `black-forest-labs/FLUX.1-dev`

**Reward models**
* **PickScore**:
  * `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`
  * `yuvalkirstain/PickScore_v1`
* **Color VQA (OCR-Color-10)**:
  * `microsoft/git-large-vqav2`
* **OCR (OCR-Color-10)**: PaddleOCR, installed in the step below.

#### OCR and Color Reward Setup

```bash
pip install paddlepaddle-gpu==2.6.2
pip install paddleocr==2.9.1
pip install python-Levenshtein
```

Then, pre-download the PaddleOCR model using the Python command line:

```python
from paddleocr import PaddleOCR
ocr = PaddleOCR(use_angle_cls=False, lang="en", use_gpu=False, show_log=False)
```

The color VQA reward uses `microsoft/git-large-vqav2` from Hugging Face and is downloaded automatically on first use.

#### Upstream Flow-GRPO, Flow-GRPO-Fast, GRPO-Guard and Other Backbones

Multi-GRPO builds on Flow-GRPO. The upstream Flow-GRPO documentation—including Flow-GRPO-Fast, GRPO-Guard, multi-reward training, additional backbones (Bagel, Qwen-Image, Qwen-Image-Edit, FLUX.1-Kontext-dev, Wan2.1), model checkpoints, FAQ, and extended setup instructions—has been moved to [docs/flow_grpo_upstream.md](docs/flow_grpo_upstream.md).

---
## 🎨 Qualitative Comparison
Our method demonstrates superior performance across different base models. Click on the images below to view high-resolution versions.

- **SD3.5-M Results:**

[![SD3.5-M](assets/SD3.5-M_qualitative_comp_page3_1.png)](assets/SD3.5-M_qualitative_comp_page3_1.png)

- **FLUX.1-Dev Results:**

[![FLUX.1-Dev](assets/FLUX.1-Dev_qualitative_comp_page1.png)](assets/FLUX.1-Dev_qualitative_comp_page1.pdf)

---
[![Star History Chart](https://api.star-history.com/svg?repos=fikry102/Multi-GRPO&type=date&legend=bottom-right)](https://www.star-history.com/#fikry102/Multi-GRPO&type=date&legend=bottom-right)


![GitHub visitors](https://visitor-badge.laobi.icu/badge?page_id=fikry102.Multi-GRPO)


<p align="center">

  <b>📘 Note:</b> This is the official repository for the paper <a href="https://arxiv.org/abs/2512.00743">Multi-GRPO</a>. This project is developed based on <a href="https://github.com/yifan123/flow_grpo">Flow-GRPO</a>. The Multi-GRPO training commands appear above.
</p>

## ⭐ Citation

If you find [Multi-GRPO](https://scholar.google.com/scholar?oi=bibs&cluster=9491474262913536400) useful for your research or projects, please cite our paper:

```bibtex
@article{lyu2025multi,
  title={Multi-GRPO: Multi-Group Advantage Estimation for Text-to-Image Generation with Tree-Based Trajectories and Multiple Rewards},
  author={Lyu, Qiang and Chen, Zicong and Wang, Chongxiao and Shi, Haolin and Gao, Shibo and Piao, Ran and Zeng, Youwei and Si, Jianlou and Ding, Fei and Li, Jing and others},
  journal={arXiv preprint arXiv:2512.00743},
  year={2025}
}

```
