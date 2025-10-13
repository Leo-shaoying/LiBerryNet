# LiBerryNet: a lightweight wildberry detector with a heterogeneous backbone and dynamic feature interaction
Automated detection of wild berries constitutes a pivotal component of precision agriculture. However, its deployment on edge platforms such as drones has long been constrained by the acute trade-off between accuracy and efficiency inherent in existing models. To overcome this bottleneck, this paper proposes LiBerryNet, a lightweight, high-performance object detection model. Through the collaborative design of an innovative backbone, neck, and decoder, it achieves an exceptional balance of accuracy and efficiency at the architectural level. Comprehensive experiments on the publicly available WildBerry dataset demonstrate that LiBerryNet achieves 52.78% mAP@50:95 with remarkably low computational overhead: merely 0.69 million parameters and 1.6 GFLOPS. Further visualisation and generalisation experiments confirm the model's robust performance and superior generalisation capabilities over baseline models in critical challenging scenarios such as occlusion, small targets, and extreme lighting conditions. This research provides a high-accuracy, high-efficiency wild berry detection solution for resource-constrained unmanned aerial vehicle (UAV) platforms, holding significant application value for advancing smart agriculture and automated harvesting technologies.
<p align="center">
  <img src="images/overall.png" width="90%">
</p>
## Dataset
The experimental evaluation in this study is based on the publicly available WildBerry dataset, the first benchmark of wild berry images collected using drones in unstructured environments such as Finnish forests and peatlands. The dataset comprises 3,516 images preprocessed to 528×396 pixels, containing 18,468 annotated bounding boxes for four berry species: Cloudberry, Bilberry, Lingonberry, and Crowberry, as illustrated below.
<p align="center">
  <img src="images/dataset.png" width="90%">
</p>
