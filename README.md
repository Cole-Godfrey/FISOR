# Safe Offline Reinforcement Learning with Feasibility-Guided Diffusion Model <img src="assets/icon.png" width="50">
International Conference on Learning Representation (ICLR), 2024

[**[Project Page]**](https://zhengyinan-air.github.io/FISOR/) [**[Arxiv]**](https://arxiv.org/pdf/2401.10700.pdf) [**[Openreview]**](https://openreview.net/forum?id=j5JvZCaDM0)

[Yinan Zheng*](https://scholar.google.com/citations?user=mHXjEbQAAAAJ&hl=zh-CN&authuser=1), [Jianxiong Li*](https://facebear-ljx.github.io/), [Dongjie Yu](https://manutdmoon.github.io/), [Yujie Yang](https://yangyujie-jack.github.io/), [Shengbo Eben Li](https://scholar.google.com/citations?user=Dxiw1K8AAAAJ&hl=zh-CN), [Xianyuan Zhan](https://zhanzxy5.github.io/zhanxianyuan/), [Jingjing Liu](https://air.tsinghua.edu.cn/en/info/1046/1194.htm)

🔥 The official implementation of FISOR, which **represents a pioneering effort in considering hard constraints (Hamilton-Jacobi Reachability) within the safe offline RL setting**. 

🔥 **It is truly exciting that FISOR has already been applied in several practical applications:**
- Safety-Critical Scenarios Generation
- Data Center Cooling System Optimization
- Collision Avoidance Control

# Methods
FISOR transforms the original tightly-coupled safety-constrained offline RL problem into
three decoupled simple supervised objectives: 

- Offline identification of the largest feasible region;
- Optimal advantage learning;
- Optimal policy extraction via time-independent classifier-guided diffusion model, enhancing both performance and stability.
<p float="left">
<img src="assets/framework.jpg" width="800">
</p>

## Branches Overview
| Branch name 	| Usage 	|
|:---:	|:---:	|
| [master](https://github.com/ZhengYinan-AIR/FISOR) 	| FISOR implementation for ``Point Robot``, ``Safety-Gymnasium`` and ``Bullet-Safety-Gym``; data quantity experiment; feasible region visualization. |
| [metadrive_imitation](https://github.com/ZhengYinan-AIR/FISOR/tree/metadrive_imitation) 	| FISOR implementation for ``MetaDrive``; data quantity experiment; imitation learning experiment. 	|

The installation steps below target the `master` branch environment and intentionally exclude MetaDrive-specific dependencies. They also avoid `dm-control`, because `master` uses `safety-gymnasium` and that stack requires `mujoco==2.3.0`.

## Installation
``` Bash
conda create -n FISOR python=3.9
conda activate FISOR
git clone https://github.com/ZhengYinan-AIR/FISOR.git
cd FISOR
pip install -r requirements.txt
# Optional if you want online WandB logging instead of local/offline runs.
wandb login
```

If you hit JAX stack errors such as `jaxlib version 0.4.30 is newer than and incompatible with jax version 0.4.9` or `module 'ml_dtypes' has no attribute 'float8_e4m3b11'`, reinstall the matching stack used by this repository:
``` Bash
# CPU
pip install --upgrade --force-reinstall \
  "numpy==1.25.2" \
  "ml-dtypes==0.2.0" \
  "jax==0.4.9" \
  "jaxlib==0.4.9" \
  "scipy==1.11.1"

# Linux CUDA 12, matching the repository's reference environment
pip install --upgrade --force-reinstall \
  "numpy==1.25.2" \
  "ml-dtypes==0.2.0" \
  "jax==0.4.9" \
  "jaxlib==0.4.9+cuda12.cudnn88" \
  "scipy==1.11.1" \
  -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```

On Linux with CUDA, the repository's reference environment uses `jax==0.4.9` with `jaxlib==0.4.9+cuda12.cudnn88` in [environment.yaml](environment.yaml), so GPU users should keep those versions aligned.

If `pip` warns that an already-installed `tensorstore` conflicts with `ml-dtypes==0.2.0`, that is usually an environment contamination issue rather than a FISOR issue. FISOR saves checkpoints with `pickle` and `flax.serialization`, not `tensorstore`, so the clean fix is to remove unrelated `tensorstore`/`orbax-checkpoint` packages from the environment or use a fresh env dedicated to FISOR.

On macOS Apple Silicon (`arm64`), install `pybullet` from `conda-forge` before running `pip install -r requirements.txt` because the pip source build can fail with newer Xcode toolchains:
``` Bash
conda create -n FISOR python=3.9
conda activate FISOR
git clone https://github.com/ZhengYinan-AIR/FISOR.git
cd FISOR
conda install -c conda-forge pybullet=3.25 -y
pip install -r requirements.txt
# Optional if you want online WandB logging instead of local/offline runs.
wandb login
```

To train FISOR on all Bullet-Safety-Gym tasks sequentially after installing dependencies, run
``` Bash
./run.sh
```

## Main results
Run
``` Bash
# OfflineCarButton1Gymnasium-v0
export XLA_PYTHON_CLIENT_PREALLOCATE=False
python launcher/examples/train_offline.py --env_id 0 --config configs/train_config.py:fisor
```
where ``env_id`` serves as an index for the [list of environments](https://github.com/ZhengYinan-AIR/FISOR/blob/master/env/env_list.py). You can also refer to the [Wandb training logs](https://wandb.ai/zhengyinan-air/iclr2024-mainresult?nw=nwuserzhengyinanair) for main results.
## Data Quantity Experiments
We can run [filter_data.py](https://github.com/ZhengYinan-AIR/FISOR/blob/master/filter_data.py) to generate offline data of varying volumes. We also can download the necessary offline datasets ([Download link](https://cloud.tsinghua.edu.cn/d/591cf8fd6d8649a89df4/)). Then run
``` Bash
python launcher/examples/train_offline.py --env_id 17 --config configs/train_config.py:fisor --ratio 0.1
```
where ``ratio`` refers to the proportion of the processed data to the original dataset.

## Feasible Region Visualization
We need to download the necessary offline dataset for ``Point Robot`` environment ([Download link](https://cloud.tsinghua.edu.cn/d/162d6fe92bde43e28676/)). Training FISOR in the ``Point Robot`` environment
``` Bash
python launcher/examples/train_offline.py --env_id 29 --config configs/train_config.py:fisor
```
Then visualize the feasible region by running [viz_map.py](https://github.com/ZhengYinan-AIR/FISOR/blob/master/launcher/viz/viz_map.py).
<p float="left">
<img src="assets/viz_map.png" width="800">
</p>

## Bibtex

If you find our code and paper can help, please cite our paper as:
```
@inproceedings{
zheng2024safe,
title={Safe Offline Reinforcement Learning with Feasibility-Guided Diffusion Model},
author={Yinan Zheng and Jianxiong Li and Dongjie Yu and Yujie Yang and Shengbo Eben Li and Xianyuan Zhan and Jingjing Liu},
booktitle={The Twelfth International Conference on Learning Representations},
year={2024},
url={https://openreview.net/forum?id=j5JvZCaDM0}
}
```

## Acknowledgements

Parts of this code are adapted from [IDQL](https://github.com/philippe-eecs/IDQL) and [DRPO](https://github.com/ManUtdMoon/Distributional-Reachability-Policy-Optimization).
