import json
import os

"""
Linux 

cd datasets
mkdir -p mix_motfish_ch/annotations
cp MOTfish/annotations/val_half.json mix_motfish_ch/annotations/val_half.json
cp MOTfish/annotations/test.json mix_motfish_ch/annotations/test.json
cd mix_motfish_ch
ln -s ../MOTfish/train motfish_train
cd ..

"""

"""

Windows 

cd datasets
mkdir mix_motfish_ch
cd mix_motfish_ch
mkdir annotations
copy MOTfish/annotations/val_half.json mix_motfish_ch/annotations/val_half.json
copy MOTfish/annotations/test.json mix_motfish_ch/annotations/test.json
mklink /D motfish_train ..\MOTfish\train
copy MOTfish/annotations/train_updated.json mix_motfish_ch/annotations/train.json

"""

mot_json = json.load(open('datasets/MOTfish/annotations/train.json', 'r'))

img_list = list()
for img in mot_json['images']:
    img['file_name'] = 'motfish_train/' + img['file_name']
    img_list.append(img)

ann_list = list()
for ann in mot_json['annotations']:
    ann_list.append(ann)

video_list = mot_json['videos']
category_list = mot_json['categories']

mix_json = dict()
mix_json['images'] = img_list
mix_json['annotations'] = ann_list
mix_json['videos'] = video_list
mix_json['categories'] = category_list


output_path = 'datasets/MOTfish/annotations/train_updated.json'
with open(output_path, 'w') as outfile:
    json.dump(mix_json, outfile)

print(f"Updated JSON file created at: {output_path}")