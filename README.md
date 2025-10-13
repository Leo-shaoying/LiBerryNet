# LiBerryNet: a lightweight wildberry detector with a heterogeneous backbone and dynamic feature interaction
Automated detection of wild berries constitutes a pivotal component of precision agriculture. However, its deployment on edge platforms such as drones has long been constrained by the acute trade-off between accuracy and efficiency inherent in existing models. To overcome this bottleneck, this paper proposes LiBerryNet, a lightweight, high-performance object detection model. Through the collaborative design of an innovative backbone, neck, and decoder, it achieves an exceptional balance of accuracy and efficiency at the architectural level. Comprehensive experiments on the publicly available WildBerry dataset demonstrate that LiBerryNet achieves 52.78% mAP@50:95 with remarkably low computational overhead: merely 0.69 million parameters and 1.6 GFLOPS. Further visualisation and generalisation experiments confirm the model's robust performance and superior generalisation capabilities over baseline models in critical challenging scenarios such as occlusion, small targets, and extreme lighting conditions. This research provides a high-accuracy, high-efficiency wild berry detection solution for resource-constrained unmanned aerial vehicle (UAV) platforms, holding significant application value for advancing smart agriculture and automated harvesting technologies.
<p align="center">
  <img src="images/overall.png" width="90%">
</p>  

## Dataset  

The experimental evaluation in this study is based on the publicly available WildBerry dataset, the first benchmark of wild berry images collected using drones in unstructured environments such as Finnish forests and peatlands. The dataset comprises 3,516 images preprocessed to 528×396 pixels, containing 18,468 annotated bounding boxes for four berry species: Cloudberry, Bilberry, Lingonberry, and Crowberry, as illustrated below.
<p align="center">
  <img src="images/dataset.png" width="60%">
</p>

Dataset Link: https://huggingface.co/datasets/FBK-TeV/WildBe  
Paper Link: https://arxiv.org/abs/2405.07550  

## How to Use  
### Requirements  
#### Note  

The code for this model requires execution within the mmdetection environment, thus necessitating the prior installation of the requisite runtime environment. The installation repository is located at https://github.com/open-mmlab/mmdetection, with installation instructions available at https://mmdetection.readthedocs.io/en/latest/get_started.html.  
The model's source code is housed within the LiBerryNet folder. The configuration file path is located at [liberrynet/configs/liberrynet-wildberry.py](https://github.com/Leo-shaoying/LiBerryNet/blob/main/liberrynet/configs/liberrynet-wildberry.py)

#### Environment and Hyperparameter Configuration  
| **Hyperparameter** | **Value** |
|--------------------|-----------|
| Input Image Size   | 640×640   |
| Epochs             | 300       |
| Batch Size         | 32        |
| Optimizer          | SGD       |
| Learning Rate      | 0.01      |
| Momentum           | 0.937     |
| Weight Decay       | 0.0005    |

1.Train  

`python tools/train.py configs/my_model/<your-config-file>`  

2.Test  

`python tools/test.py <your-config-file> <your-model-weights-file> --out <save-pickle-path>`  

## Experiments Results  
### Comparison with SOTA and Lightweight Models  

| **SOTA Models** | **mAP<sub>50:95</sub> (%)** | **Params (M)** | **FLOPs (G)** | **Size (MB)** |
|-----------------|------------------------------|----------------|----------------|----------------|
| Faster R-CNN [26] | 54.90 | 41.36 | 182.0 | 83.4 |
| DETR [27] | 53.40 | 6.09 | 11.7 | 11.8 |
| LeYOLO [28] | 53.01 | 1.08 | 2.5 | 2.7 |
| WildB-YOLO | 52.35 | 0.62 | 2.5 | 1.5 |
| ForestBerryNet | 51.05 | 0.38 | 1.4 | 1.2 |
| Light-CSPNet [29] | 53.23 | 5.96 | 27 | 12.1 |
| Detect-COF [30] | 51.74 | 1.81 | 6.9 | 3.9 |
| RTFD [31] | 48.25 | 1.26 | 1.44 | 2.5 |
| YOLOv10n-CGD [32] | 50.96 | 1.72 | 4.8 | 4.5 |
| YOLO-LM [33] | 54.23 | 10.17 | 19.5 | 19.8 |
| Pineapple-YOLO [34] | 53.43 | 6.01 | 13.2 | 11.7 |
| TP-YOLO [35] | 46.51 | 0.81 | 8.5 | 1.9 |
| MobileNet-SSD [36] | 32.30 | 3.10 | 0.7 | 5.0 |
| LiBerryNet (Ours) | 52.78 | 0.69 | 1.6 | 1.8 |  

### Generalisation Ability  
The figure below presents visualised qualitative results that further elucidate the origins of this advantage. The [Field-Blueberry](https://www.kaggle.com/datasets/zhengkunli3969/blueberry-detection-dataset) dataset introduces open farmland scenarios markedly distinct from the woodland environments in which the model was originally trained, while the [RaspberrySet](https://zenodo.org/records/7014728) dataset introduces an entirely new berry category and its varying stages of ripeness. LiBerryNet's robust performance in unfamiliar environments conclusively demonstrates that the model has successfully learned generalisable feature representations rather than merely overfitting to training data, heralding its broad prospects for practical deployment.  

<p align="center">
  <img src="images/Generalisation.png" width="90%">
</p>  

### Visualisation  
The heatmap provides visual confirmation of LiBerryNet's superiority in challenging scenarios. When confronted with leaf occlusion or densely clustered small objects, the baseline model exhibits diffuse activation regions that fail to focus precisely. In contrast, LiBerryNet's heatmap displays highly concentrated bright spots accurately centred on the target. Similarly, in overexposed scenes, the baseline model is noticeably disrupted by bright areas. In contrast, LiBerryNet effectively suppresses background illumination noise, firmly anchoring attention on the berry targets. In low-light scenarios where the baseline model struggles to generate meaningful activation regions, our model consistently produces clear, distinct activation hotspots, accurately pinpointing the targets.  

<p align="center">
  <img src="images/Challenge.png" width="90%">
</p> 




