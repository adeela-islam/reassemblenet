import argparse
import json
import os
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from PIL import Image
from tqdm import tqdm


def isolate_fragment(image):
    bounds = image.getchannel("A").getbbox()
    if bounds is None:
        raise ValueError("Empty fragment alpha mask")
    crop = image.crop(bounds)
    rgb = Image.new("RGB", crop.size, "white")
    rgb.paste(crop, mask=crop.getchannel("A"))
    return np.asarray(rgb), np.asarray(crop.getchannel("A")), np.array(bounds[:2])


def rotate_observed_view(rgb, alpha, radians):
    h, w = alpha.shape
    side = int(np.ceil(np.hypot(w, h))) + 34
    pivot = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
    matrix = cv2.getRotationMatrix2D(tuple(pivot), -np.degrees(radians), 1.0)
    matrix[:, 2] += (side - 1) / 2.0 - pivot
    image = cv2.warpAffine(rgb, matrix, (side, side), borderValue=(255, 255, 255))
    mask = cv2.warpAffine(alpha, matrix, (side, side))
    return image, mask, cv2.invertAffineTransform(matrix)


def extract_boundary_keypoints(image, mask, count, rng):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)[:, 0]
    response = cv2.dilate(cv2.cornerHarris(gray, 2, 3, 0.04), None)
    candidates = contour[response[contour[:, 1], contour[:, 0]] > 0.001 * response.max()]
    if len(np.unique(candidates, axis=0)) < 20:
        warnings.warn("Fewer than 20 distinct Harris candidates; sampling full boundary")
        candidates = contour
    distances = np.full(len(candidates), np.inf)
    index = rng.integers(len(candidates))
    indices = []
    for _ in range(min(count, len(candidates))):
        indices.append(index)
        distances = np.minimum(distances, np.square(candidates - candidates[index]).sum(1))
        index = distances.argmax()
        if distances[index] == 0:
            break
    if len(indices) < 20:
        raise ValueError("Fewer than 20 distinct boundary points")
    xy = candidates[sorted(indices)]
    x, y = xy.T

    def derivative(source, dx, dy):
        return cv2.Sobel(source, cv2.CV_32F, dx, dy)[y, x]

    angle = np.arctan2(derivative(gray, 0, 1), derivative(gray, 1, 0))
    xx, yy, cross = derivative(gray, 2, 0), derivative(gray, 0, 2), derivative(gray, 1, 1)
    curvature = (xx + yy) ** 2 / (xx * yy - cross ** 2 + 1e-6)
    geometry = np.stack((angle / np.pi, np.arctan(curvature) * (2.0 / np.pi)), axis=1)
    return xy, geometry


@torch.no_grad()
def encode_resnet_features(model, image, mask, xy, device):
    x, y, w, h = cv2.boundingRect(mask)
    side = max(w, h)
    square = np.full((side, side, 3), 255, dtype=np.uint8)
    dy, dx = (side - h) // 2, (side - w) // 2
    square[dy:dy + h, dx:dx + w] = image[y:y + h, x:x + w]
    whole = torch.from_numpy(cv2.resize(square, (224, 224), interpolation=cv2.INTER_AREA))[None]
    padded = cv2.copyMakeBorder(image, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    patches = torch.from_numpy(np.stack([padded[int(j):int(j) + 32, int(i):int(i) + 32] for i, j in xy]))

    local = F.interpolate(patches.to(device).permute(0, 3, 1, 2).float(), size=(224, 224), mode="bilinear", align_corners=False)
    batch = torch.cat((whole.to(device).permute(0, 3, 1, 2).float(), local))
    mean = batch.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = batch.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    normalized = ((batch / 255.0 - mean) / std).to(next(model.parameters()).dtype).contiguous()
    feats = model(normalized).flatten(1).float().cpu()
    return feats[:1].clone(), feats[1:].clone()


def encode_sprite(image, mask, center, canvas):
    x, y, w, h = cv2.boundingRect(mask)
    rgba = cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_RGB2BGRA)
    rgba[..., 3] = mask[y:y + h, x:x + w]
    ok, encoded = cv2.imencode(".png", rgba)
    if not ok:
        raise ValueError("Could not encode fragment sprite")
    return encoded.tobytes(), (center - [x, y]).tolist(), max(canvas)


def process_puzzle(folder, model, views, count, device, rng, save_sprites=False):
    with (folder / "data.json").open() as stream:
        fragments = json.load(stream)["fragments"]
    pieces = []
    canvas = None
    for i, fragment in enumerate(fragments):
        path = folder / Path(fragment["filename"]).with_suffix(".png").name
        with Image.open(path) as source:
            if source.mode != "RGBA" or (canvas and canvas != source.size):
                raise ValueError(f"{path}: expected RGBA fragments on a shared canvas")
            canvas = source.size
            rgb, alpha, offset = isolate_fragment(source)
        samples = []
        for _ in range(1 if i == 0 else views):
            angle = 0.0 if i == 0 else rng.uniform(-np.pi, np.pi)
            image, mask, inverse = rotate_observed_view(rgb, alpha, angle)
            xy, geom = extract_boundary_keypoints(image, mask, count, rng)
            global_feat, local_feat = encode_resnet_features(model, image, mask, xy, device)
            center = xy.mean(0)
            target = inverse @ np.append(center, 1) + offset
            samples.append(dict(
                poly=torch.tensor(xy - center, dtype=torch.float32),
                geom_feats=torch.from_numpy(geom),
                local_texture_feats=local_feat,
                global_texture_feats=global_feat,
                pose=torch.tensor([*target, np.cos(angle), -np.sin(angle)], dtype=torch.float32),
            ))
            if save_sprites:
                samples[-1]["sprite"] = encode_sprite(image, mask, center, canvas)
        pieces.append(samples)
    return dict(format="observed-v1", puzzle_name=folder.name, canvas=canvas, pieces=pieces)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("path/to/RePAIR"))
    parser.add_argument("--output", type=Path, default=Path("repair_processed"))
    parser.add_argument("--weights", type=Path, default=Path("feature_extractor.pt"))
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--points", type=int, default=100)
    parser.add_argument("--split", choices=("train", "test", "both"), default="both")
    args = parser.parse_args()

    cv2.setNumThreads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = nn.Sequential(*list(models.resnet18(weights=None).children())[:-1])
    if args.weights.exists():
        encoder.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    encoder.eval().to(device)
    args.output.mkdir(parents=True, exist_ok=True)

    for split, name, views, seed in (("test", "jsons_test", 1, 43), ("train", "jsons", args.views, 42)):
        if args.split not in ("both", split):
            continue
        target = args.output / name
        target.mkdir(parents=True, exist_ok=True)
        puzzles = sorted((args.root / split).glob("puzzle_*"))
        for i, folder in enumerate(tqdm(puzzles, desc=split)):
            data = process_puzzle(
                folder, encoder, views, args.points, device,
                np.random.default_rng([seed, i]), save_sprites=(split == "test"),
            )
            torch.save(data, target / f"data_{i:03d}.pt")


if __name__ == "__main__":
    main()
