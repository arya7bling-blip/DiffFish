## DiffFish

**DiffFish is the first to apply diffusion models to multi-target fish tracking.**

## Abstract
In aquaculture, precise monitoring of fish behavior is crucial for breeding superior strains. Traditional tracking methods face challenges such as occlusion, deformation, and complex underwater environments. To address these, we propose DiffFish, a diffusion model-based framework that unifies object detection and association for multi-object fish tracking. DiffFish employs dynamic fish mask insertion and a random frame-skipping strategy to enhance robustness and reduce trajectory fragmentation. Experimental results on the LC-MOT dataset demonstrate DiffFish's superior performance with 93.9\% MOTA and 75.6\% IDF1, outperforming existing methods. This approach provides an efficient solution for analyzing fish motion and behavior in aquaculture.

## Tracking performance

### Results on LC-MOT test set

| Method       | HOTA     | MOTA     | IDF1     | AssA     | DetA     |
|--------------|----------|----------|----------|----------|----------|
| SORT         | 44.5     | 78.1     | 46.9     | 30.2     | 68.9     |
| DeepSORT     | 45.2     | 81.8     | 45.6     | 28.4     | 70.5     |
| CenterTrack  | 47.8     | 84.6     | 50.1     | 29.6     | 71.4     |
| ByteTrack    | 43.7     | 77.8     | 49.6     | 33.2     | 68.9     |
| OC-SORT      | 48.8     | 81.2     | 51.1     | 35.6     | 72.8     |
| DiffMOT      | 58.6     | 86.9     | 55.3     | 37.1     | 75.7     |
| MOTIP        | 61.8     | 85.2     | 61.2     | 50.6     | **79.4** |
| StrongSORT   | 59.3     | 72.6     | 69.5     | 49.7     | 61.8     |
| FairMOT      | 39.6     | 78.7     | 40.5     | 24.8     | 65.9     |
| MotionTrack  | 52.8     | 83.7     | 54.6     | 34.5     | 74.9     |
| TransTrack   | 45.3     | 82.6     | 42.4     | 28.9     | 68.1     |
| TrackFormer  | 55.4     | 56.3     | 51.9     | 52.3     | 55.6     |
| **DiffFish** | **66.4** | **93.9** | **75.6** | **56.9** | 75.5     |

### Results on UD-MFT test set

| Method       | HOTA     | MOTA     | IDF1     | AssA     | DetA     |
|--------------|----------|----------|----------|----------|----------|
| SORT         | 32.8     | 66.7     | 30.6     | 19.3     | 56.2     |
| IOUTrack     | 35.2     | 71.5     | 34.1     | 21.1     | 58.9     |
| ByteTrack    | 35.6     | 56.4     | 38.1     | 24.8     | 52.2     |
| OCSort       | 39.6     | 70.8     | 46.7     | 28.4     | 55.3     |
| CenterTrack  | 36.4     | 74.2     | 37.3     | 22.8     | 58.4     |
| DeepSORT     | 24.7     | 69.6     | 21.5     | 10.8     | 61.3     |
| FairMOT      | 16.3     | 31.4     | 15.5     | 9.4      | 29.0     |
| GTR          | 30.9     | 60.1     | 32.9     | 19.4     | 49.8     |
| TraDes       | 38.4     | 77.7     | 39.7     | 24.5     | 60.4     |
| QDTrack      | 41.5     | 80.2     | 45.3     | 27.6     | 62.5     |
| **DiffFish** | **59.6** | **83.1** | **74.1** | **55.8** | **73.3** |

### Visualization results on LC-MOT dataset

![LC-MOT](img/LC-MOT.jpg)

### Visualization results on LC-MOT dataset

![UD-MFT](img/UD-MFT.jpg)

## Installation

Step1. Install requirements for DiffFish.

```
git clone https://github.com/arya7bling-blip/DiffFish.git
cd DiffFish
pip install -r requirements.txt
python setup.py develop
```

Step2. Install [pycocotools](https://github.com/cocodataset/cocoapi).

```
pip install cython; pip install 'git+https://github.com/cocodataset/cocoapi.git#subdirectory=PythonAPI'
```

Step3. Others

```
pip install cython_bbox
```

Step4. Install detectron2

```
git clone https://github.com/facebookresearch/detectron2.git
python -m pip install -e detectron2
```

## Data preparation

Download [LC-MOT](https://zenodo.org/records/17719647) put them under <DiffFish_HOME>/datasets.

The DOI of this dataset is https://doi.org/10.5281/zenodo.17719647.

Datasets in the following formats can also be used.

```
datasets
   |——————mot
   |        └——————train
   |        └——————test
   └——————crowdhuman
   |         └——————Crowdhuman_train
   |         └——————Crowdhuman_val
   |         └——————annotation_train.odgt
   |         └——————annotation_val.odgt
   └——————MOT20
   |        └——————train
   |        └——————test
   └——————dancetrack
   |        └——————train
   |        └——————test
   └——————Cityscapes
   |        └——————images
   |        └——————labels_with_ids
   └——————ETHZ
            └——————eth01
            └——————...
            └——————eth07
```

Then, you need to turn the datasets to COCO format and mix different training data:

```
cd <DiffFish_HOME>
python tools/convert_mot17_to_coco.py
python tools/convert_dancetrack_to_coco.py
python tools/convert_mot20_to_coco.py
python tools/convert_crowdhuman_to_coco.py
python tools/convert_cityperson_to_coco.py
python tools/convert_ethz_to_coco.py
python tools/convert_fish_to_coco.py
```

Before mixing different datasets, you need to follow the operations in [mix_xxx.py](https://github.com/ifzhang/ByteTrack/blob/c116dfc746f9ebe07d419caa8acba9b3acfa79a6/tools/mix_data_ablation.py#L6) to create a data folder and link. Finally, you can mix the training data:

```
cd <DiffFish_HOME>
python tools/mix_data_ablation.py
python tools/mix_data_test_mot17.py
python tools/mix_data_test_mot20.py
python tools/mix_data_test_fish.py
```

## Model zoo

You can download our model weight from [our model zoo](https://drive.google.com/file/d/16jeJDVZ5Z2QlEs_Z_GpjFyW3mIPlAyX-/view?usp=sharing).

## Training

The  pretrained YOLOX model can be downloaded from [model zoo](https://drive.google.com/file/d/1zaWkPXwbWUbO42pdagOIwcVi0aaDer0y/view?usp=sharing). After downloading the pretrained models, you can put them under <DiffFish_HOME>/pretrained.

- **Train MOT20 test model**

```
cd <DiffFish_HOME>
python tools/train.py -f exps/example/mot/yolox_x_diffusion_det_mot20.py -d 1 -b 2 -o -c pretrained/diffFish_LCMOT_ckpt.tar
python tools/train.py -f exps/example/mot/yolox_x_diffusion_track_mot20.py -d 1 -b 2 -o -c tools/DiffFish_outputs/yolox_x_diffusion_det_mot20/best_ckpt.pth.tar
```

## Tracking

- **Test on MOT20**

```
cd <DiffFish_HOME>
python tools/track.py -f exps/example/mot/yolox_x_diffusion_track_mot20.py -c tools/DiffFish_outputs/yolox_x_diffusion_track_mot20/best_ckpt.pth.tar -b 1 -d 1 --fuse
```


## Acknowledgement

A large part of the code is borrowed from [ByteTrack](https://github.com/ifzhang/ByteTrack), [DiffusionDet](https://github.com/ShoufaChen/DiffusionDet) and [DiffuisonTrack](https://github.com/RainBowLuoCS/DiffusionTrack) thanks for their wonderful works.

