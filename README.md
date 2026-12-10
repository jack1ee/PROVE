<div align="center">

<h1>PROVE</h1>

<p><strong>PROVE: Parsing Cross-View Steps, Relating Correspondence and Correctness, and Order-Aware Verification for Ego-to-Exo Imitation Error Detection</strong></p>

<p><strong>AAAI 2027 Accepted Paper</strong></p>

<p>
  <a href="https://aaai.org/conference/aaai/aaai-27/"><img src="https://img.shields.io/badge/AAAI_2027-Accepted-0a66c2?style=for-the-badge" alt="AAAI 2027 Accepted"></a>
  <a href="https://arxiv.org/abs/2612.14691"><img src="https://img.shields.io/badge/arXiv-2612.14691-b31b1b?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="arXiv:2612.14691"></a>
  <a href="https://huggingface.co/datasets/HeqianQiu/EgoMe"><img src="https://img.shields.io/badge/Dataset-EgoMe-fcd022?style=for-the-badge&amp;logo=huggingface" alt="EgoMe dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="MIT License"></a>
</p>

<p>
  <a href="https://arxiv.org/abs/2612.14691">Paper</a> |
  <a href="https://huggingface.co/datasets/HeqianQiu/EgoMe">Dataset</a> |
  <a href="#citation">Citation</a>
</p>

</div>

<p align="center">
  <a href="figs/method.pdf"><img src="figs/method.png" width="95%" alt="PROVE overview showing the Parse, Relate, and Verify stages"></a>
</p>

## Overview

Code for [AAAI 2027] PROVE, a Parse–Relate–Verify framework for ego-to-exo imitation error detection.

- **Parse** localizes steps in both videos and injects Exo context into the Ego encoder.
- **Relate** predicts correspondence and conditional correctness for each retained Ego–Exo step pair.
- **Verify** aggregates correctness using procedural order and a learned null option for steps without a reliable reference.

## Setup

Run the commands from the repository root with PyTorch installed.

```bash
python -m pip install -r requirements.txt
```

To build the optional CUDA attention kernel in place, use a CUDA toolkit that matches PyTorch.

```bash
(cd prove/models/attention && python setup.py build_ext --inplace)
```

## Prepare Data

Download the [EgoMe annotations](https://huggingface.co/datasets/HeqianQiu/EgoMe) and convert the raw splits.

```bash
export EGOME=/path/to/EgoMe
python prepare_splits.py --data-root "$EGOME" --raw-annotations "$EGOME/Annotation"
```

- **Video features.** Use TSP or another encoder such as VideoMAE. Save one float32 `[clips, channels]` `.npy` file per annotation ID in each view's feature folder. [TSP](https://github.com/HumamAlwassel/TSP) · [VideoMAE](https://github.com/MCG-NJU/VideoMAE)
- **Text features.** Encode step descriptions with frozen BGE in annotation order after removing correctness prefixes. Save the tensor under `fine_features` in each `<annotation_id>.pt` file. [BGE](https://huggingface.co/BAAI/bge-base-zh-v1.5)

Set the feature paths and dimensions in [`configs/prove.yaml`](configs/prove.yaml).

## Training

```bash
python train.py --data-root "$EGOME" --output-dir runs/prove
```

All runs use `configs/prove.yaml` by default. Use `train.py --help` for ablations, held-out procedures, and checkpoint resume.

## Evaluation

```bash
python eval.py --data-root "$EGOME" --checkpoint runs/prove/model-best.pth \
  --split test --output-dir runs/test
```

Use the training variant when evaluating an ablation checkpoint. See `eval.py --help` for alternative matchers and prediction-file evaluation.

## Visualization and Profiling

```bash
python visualize.py --data-root "$EGOME" --checkpoint runs/prove/model-best.pth \
  --output-dir runs/figures
python profile_model.py --output-dir runs/profile
```

## Citation

Cite PROVE using the entry below. [arXiv:2612.14691](https://arxiv.org/abs/2612.14691)

```bibtex
@misc{li2026prove,
  title = {{PROVE}: Parsing Cross-View Steps, Relating Correspondence and Correctness, and Order-Aware Verification for Ego-to-Exo Imitation Error Detection},
  author = {Li, Xiang and Qiu, Heqian and Shi, Zhaofeng and Wang, Lanxiao and Xu, Linfeng and Li, Hongliang},
  year = {2026},
  eprint = {2612.14691},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2612.14691}
}
```

### Related Work

PROVE uses EgoMe and follows the SAVA-X evaluation protocol. The survey provides a broader view of egocentric vision. [SAVA-X](https://arxiv.org/abs/2603.12764) · [EgoMe](https://arxiv.org/abs/2501.19061) · [Egocentric vision survey](https://link.springer.com/article/10.1007/s11633-025-1599-4)

```bibtex
@inproceedings{li2026savax,
  title = {{SAVA-X}: Ego-to-Exo Imitation Error Detection via Scene-Adaptive View Alignment and Bidirectional Cross View Fusion},
  author = {Li, Xiang and Qiu, Heqian and Wang, Lanxiao and Qiu, Benliu and Meng, Fanman and Xu, Linfeng and Li, Hongliang},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages = {28062--28073},
  year = {2026},
  url = {https://arxiv.org/abs/2603.12764}
}

@misc{qiu2025egome,
  title = {{EgoMe}: A New Dataset and Challenge for Following Me via Egocentric View in Real World},
  author = {Qiu, Heqian and Shi, Zhaofeng and Wang, Lanxiao and Xiong, Huiyu and Li, Xiang and Li, Hongliang},
  year = {2025},
  eprint = {2501.19061},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2501.19061}
}

@article{li2026egocentricsurvey,
  title = {Challenges and Trends in Egocentric Vision: A Survey},
  author = {Li, Xiang and Qiu, Heqian and Wang, Lanxiao and Zhang, Hanwen and Qi, Chenghao and Han, Linfeng and Xiong, Huiyu and Li, Hongliang},
  journal = {Machine Intelligence Research},
  volume = {23},
  number = {1},
  pages = {1--33},
  year = {2026},
  doi = {10.1007/s11633-025-1599-4}
}
```

## Acknowledgments

For the comparison implementation, see the [SAVA-X project](https://github.com/jack1ee/SAVAX). See [LICENSE](LICENSE) and [LICENSES](LICENSES) for licensing and third-party notices.
