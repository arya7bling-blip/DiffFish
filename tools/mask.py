import os
import cv2
import torch
import sys
import numpy as np
from segment_anything import sam_model_registry, SamPredictor
from pathlib import Path
import json

def load_sam_model(model_type="vit_b", checkpoint_path="sam_vit_b_01ec64.pth"):
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    sam = sam.cuda()  # use GPU
    predictor = SamPredictor(sam)
    return predictor

def parse_mot_labels(label_path):
    bboxes = []
    with open(label_path, "r") as f:
        for line in f:
            fields = line.strip().split(",")
            if len(fields) < 6:
                continue
            obj_id = int(fields[1])
            x, y, w, h = map(int, fields[2:6])
            bboxes.append({
                "id": obj_id,
                "bbox": [x, y, w, h]
            })
    return bboxes


def run_sam_on_image(predictor, image_path, label_path, output_root):
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Unable to read images: {image_path}")
        return
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    predictor.set_image(image_rgb)

    os.makedirs(output_root, exist_ok=True)
    fish_count = 0

    with open(label_path, "r") as f:
        for line in f:
            fields = line.strip().split(",")
            if len(fields) < 6:
                continue
            frame_id, obj_id, x, y, w, h = map(int, fields[:6])
            input_box = np.array([x, y, x + w, y + h])
            masks, scores, logits = predictor.predict(box=input_box, multimask_output=False)

            if masks is None or len(masks) == 0:
                continue

            # --- Step 1: Preliminary mask ---
            raw_mask = masks[0].astype(np.uint8) * 255

            # --- Step 2: Morphological closed operation ---
            kernel = np.ones((5, 5), np.uint8)
            closing = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

            # --- Step 3: Distance transform + threshold, find the seed region ---
            dist_transform = cv2.distanceTransform(closing, cv2.DIST_L2, 5)
            ret, sure_fg = cv2.threshold(dist_transform, 0.2 * dist_transform.max(), 255, 0)
            sure_fg = np.uint8(sure_fg)

            # --- Step 4: Background region & unknown region ---
            sure_bg = cv2.dilate(closing, kernel, iterations=3)
            unknown = cv2.subtract(sure_bg, sure_fg)

            # --- Step 5: Preparation for the watershed ---
            ret, markers = cv2.connectedComponents(sure_fg)
            markers = markers + 1
            markers[unknown == 255] = 0

            # --- Step 6: Watershed ---
            image_for_ws = image.copy()
            markers = cv2.watershed(cv2.cvtColor(image_for_ws, cv2.COLOR_BGR2RGB), markers)
            segments = (markers > 1).astype(np.uint8)

            # --- Step 7: Select the segment closest to the bbox ---
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(segments, connectivity=8)
            bbox_center = np.array([x + w / 2, y + h / 2])
            min_dist = float('inf')
            best_label = -1

            for i in range(1, num_labels):  # Skip the background
                cx, cy = centroids[i]
                dist = np.linalg.norm(np.array([cx, cy]) - bbox_center)
                if dist < min_dist:
                    min_dist = dist
                    best_label = i

            # --- Step 8: Construct refined masking codes ---
            refined_mask = np.where(labels == best_label, 255, 0).astype(np.uint8)

            # --- Step 9: Expansion mask to restore the tail ---
            dilated = cv2.dilate(refined_mask, kernel, iterations=1)

            # --- Step 10: Limited to the original SAM mask range ---
            refined_mask = np.logical_and(dilated, raw_mask).astype(np.uint8) * 255

            # --- Step 11: Recovering the tail region based on the original mask ---
            # 1. Find the edge of refined masking code
            edges = cv2.Canny(refined_mask, 100, 200)
            # 2. The extended edge is used as a supplementary region candidate
            edge_dilate = cv2.dilate(edges, kernel, iterations=5)
            # 3. Find the part of the raw_mask near the edge but not in the refined_mask
            recover_candidate = np.logical_and(edge_dilate, raw_mask)
            recover_region = np.logical_and(recover_candidate, np.logical_not(refined_mask))
            # 4. Adding recover_region to refined_mask
            refined_mask = np.logical_or(refined_mask, recover_region).astype(np.uint8) * 255

            if refined_mask.sum() == 0:
                print(f"⚠️ fish_id={obj_id} There is no effective mask after separation, skip")
                continue

            # --- Step 11: Save ---
            crop_rgb = image[y:y+h, x:x+w]
            crop_mask = refined_mask[y:y+h, x:x+w]

            fish_save_path = os.path.join(output_root, f"fish_{frame_id}_{obj_id:03d}.jpg")
            mask_save_path = os.path.join(output_root, f"fish_{frame_id}_{obj_id:03d}_mask.png")
            cv2.imwrite(fish_save_path, crop_rgb)
            cv2.imwrite(mask_save_path, crop_mask)
            fish_count += 1

    print(f"✅ {fish_count} fish have been successfully extracted and saved to：{output_root}")


if __name__ == "__main__":
    image_path = r"D:\yuan\project\DiffFish\datasets\fish\000001.jpg"
    label_path = r"D:\yuan\project\DiffFish\datasets\fish\000001.txt"
    output_root = r"D:\yuan\project\DiffFish\datasets\fish_mask"

    predictor = load_sam_model(model_type="vit_b", checkpoint_path="sam_vit_b_01ec64.pth")
    run_sam_on_image(predictor, image_path, label_path, output_root)
