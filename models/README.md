# Model Weights

Download the following model weights and place them in this directory:

| File | Source | Description |
|------|--------|-------------|
| `yolov8x_idd.pt` | Fine-tune YOLOv8x on [IDD](https://idd.insaan.iiit.ac.in/) | Vehicle detection |
| `helmet_classifier.pt` | Fine-tune on [Roboflow Helmet v3](https://roboflow.com) | Helmet detection |
| `lane_segmentation.pt` | Fine-tune on [CULane](https://xingangpan.github.io/projects/CULane.html) | Lane segmentation |
| `wpod_net.h5` | [WPOD-Net](https://github.com/sergiomsilva/alpr-unconstrained) | License plate localization |
| `violation_classifier.pt` | Train ResNet-50 multi-label head | Violation classification |
| `traffic_light.pt` | Fine-tune on [LISA](https://cvrr.ucsd.edu/LISA/lisa-traffic-sign-dataset.html) | Traffic light state |

## Quick Start (Demo without weights)

All modules have mock fallbacks — you can run the demo without any weights:

```bash
python demo/run_demo.py
```

## Training Instructions

See `utils/config.py` for dataset paths and training hyperparameters.
