"""
Standalone hand-landmark inference for GU2Net on Mac (CPU/MPS).

Place this file inside  YOLO_Universal_Anatomical_Landmark_Detection/universal_landmark_detection/
and run it from THAT directory (so the `model` package imports work).

It loads the pretrained best.pt, runs ONLY the hand head on a folder of JPGs,
and writes 37 predicted (x, y) landmarks per image + an overlay PNG.
No chest/cephalometric data and no all.csv needed.
"""

import os
import csv
import argparse
import numpy as np
from PIL import Image, ImageDraw
import torch

from model.utils.yamlConfig import get_config
from model.networks import get_net

# IMPORTANT: this is the order best.pt was TRAINED in (README example: -n chest cephalometric hand).
# The shipped config.yaml lists a different order, so we fix it here or the weights load wrong.
NAME_LIST = ['chest', 'cephalometric', 'hand']
MODEL_NAME = 'gln'          # README example: -m gln
LOCAL_NET = 'u2net'         # README example: -l u2net


def build_model(opts):
    """Build the exact GU2Net (gln + u2net) architecture best.pt was trained with."""
    dataset = opts['dataset']
    out_ch = [dataset[name]['num_landmark'] for name in NAME_LIST]
    if opts.use_background_channel:
        out_ch = [c + 1 for c in out_ch]
    in_ch = [1] * len(NAME_LIST)

    local_params = {'in_channels': in_ch, 'out_channels': out_ch}
    global_params = dict(opts[MODEL_NAME]['globalNet_params'])   # scale_factor, kernel_size, dilations
    global_params['in_channels'] = in_ch
    global_params['out_channels'] = out_ch

    return get_net(MODEL_NAME)(get_net(LOCAL_NET), local_params, global_params)


def preprocess(path, size_wh):
    """Replicates model/datasets/hand.py readImage()."""
    img = Image.open(path).convert('L')
    origin_size = img.size                         # (W_orig, H_orig)
    img = img.resize(size_wh)                       # (W, H)
    arr = np.array(img)                             # (H, W)
    arr = np.expand_dims(np.transpose(arr, (1, 0)), 0).astype(np.float32)  # (1, W, H)
    arr[0] = (arr[0] - arr[0].mean()) / (arr[0].std() + 1e-20)
    return torch.FloatTensor(arr).unsqueeze(0), origin_size   # (1,1,W,H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-C', '--config', default='config.yaml')
    ap.add_argument('-c', '--checkpoint', default='best.pt')
    ap.add_argument('-i', '--input_dir', required=True, help='folder of hand .jpg images')
    ap.add_argument('-o', '--output_dir', default='hand_landmark_out')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps'],
                    help='cpu is safest; mps is faster on M-series but may hit unsupported ops')
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    use_mps = args.device == 'mps' and torch.backends.mps.is_available()
    device = torch.device('mps' if use_mps else 'cpu')

    opts = get_config(args.config)
    dataset = opts['dataset']
    hand_idx = NAME_LIST.index('hand')              # task_idx = 2
    size_wh = tuple(dataset['hand']['size'])        # (W, H) the model expects, e.g. (368, 512)
    n_land = dataset['hand']['num_landmark']        # 37

    model = build_model(opts)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    print(f"loaded {args.checkpoint} | hand task_idx={hand_idx} | input size {size_wh} | {n_land} landmarks | device={device}")

    rows = []
    jpgs = sorted(f for f in os.listdir(args.input_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    if not jpgs:
        raise SystemExit(f"No images found in {args.input_dir}")

    Wm, Hm = size_wh
    for fn in jpgs:
        path = os.path.join(args.input_dir, fn)
        x, (W0, H0) = preprocess(path, size_wh)
        with torch.no_grad():
            out = model(x.to(device), hand_idx)['output'][0].cpu().numpy()   # (C, W, H)
        out = out[:n_land]                            # drop background channel if present

        pts = []
        for c in range(n_land):
            wi, hi = np.unravel_index(int(np.argmax(out[c])), out[c].shape)   # (w_idx, h_idx)
            pts.append((round(wi * (W0 / Wm), 2), round(hi * (H0 / Hm), 2)))

        row = {'image': fn}
        for i, (px, py) in enumerate(pts):
            row[f'L{i}_x'], row[f'L{i}_y'] = px, py
        rows.append(row)

        vis = Image.open(path).convert('RGB')
        dr = ImageDraw.Draw(vis)
        r = max(3, int(min(W0, H0) * 0.004))
        for i, (px, py) in enumerate(pts):
            dr.ellipse([px - r, py - r, px + r, py + r], fill=(255, 0, 0))
            dr.text((px + r, py - r), str(i), fill=(255, 255, 0))
        vis.save(os.path.join(args.output_dir, os.path.splitext(fn)[0] + '_pred.png'))
        print('done:', fn)

    keys = ['image'] + [f'L{i}_{a}' for i in range(n_land) for a in ('x', 'y')]
    with open(os.path.join(args.output_dir, 'hand_landmarks.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} rows -> {os.path.join(args.output_dir, 'hand_landmarks.csv')}")


if __name__ == '__main__':
    main()
