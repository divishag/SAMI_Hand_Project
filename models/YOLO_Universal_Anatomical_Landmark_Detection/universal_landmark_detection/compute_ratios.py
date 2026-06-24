"""
Compute the 5 within-hand (Section D) ratios from hand_landmarks.csv.

Landmark index -> anatomy mapping below was read off labeled_check.png.
If a wrist/metacarpal point looks wrong when you zoom in, just change its number here.
"""
import csv
import math
import argparse
import statistics as st

# ---------- LANDMARK MAP (edit a number if a point is mislabeled) ----------
# Fingertips
THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP = 20, 24, 28, 32, 36
# Knuckles (MCP = base of the finger)
THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 18, 21, 25, 29, 33
# Base of the MIDDLE finger's metacarpal (3rd metacarpal base, in the wrist row)
MIDDLE_META_BASE = 15
# Outer wrist points (left & right edge of the carpal row)
WRIST_LEFT, WRIST_RIGHT = 13, 17
# --------------------------------------------------------------------------


def pt(row, i):
    return float(row[f'L{i}_x']), float(row[f'L{i}_y'])

def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def mid(a, b):
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def ratios_for(row):
    P = lambda i: pt(row, i)
    wrist_center = mid(P(WRIST_LEFT), P(WRIST_RIGHT))

    hand_length       = dist(P(MIDDLE_TIP), wrist_center)         # middle tip -> wrist
    hand_width        = dist(P(INDEX_MCP), P(PINKY_MCP))          # across the knuckles
    wrist_breadth     = dist(P(WRIST_LEFT), P(WRIST_RIGHT))
    index_len         = dist(P(INDEX_TIP), P(INDEX_MCP))          # digit 2 length
    ring_len          = dist(P(RING_TIP), P(RING_MCP))            # digit 4 length
    middle_phalanges  = dist(P(MIDDLE_TIP), P(MIDDLE_MCP))        # finger bones, middle
    middle_metacarpal = dist(P(MIDDLE_MCP), P(MIDDLE_META_BASE))  # palm bone, middle
    palm_length       = dist(P(MIDDLE_MCP), wrist_center)         # knuckle -> wrist

    return {
        'hand_width_to_length':  hand_width / hand_length,
        'wrist_breadth_index':   wrist_breadth / hand_length,
        'finger_to_palm':        middle_phalanges / palm_length,
        'ratio_2d_4d':           index_len / ring_len,
        'metacarpal_to_phalanx': middle_metacarpal / middle_phalanges,
        # raw pixel lengths, for transparency / debugging
        'hand_length_px':        hand_length,
        'hand_width_px':         hand_width,
        'wrist_breadth_px':      wrist_breadth,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True, help='path to hand_landmarks.csv')
    ap.add_argument('-o', '--out', default='hand_ratios.csv')
    args = ap.parse_args()

    with open(args.csv) as f:
        rows = list(csv.DictReader(f))

    out = []
    for r in rows:
        try:
            d = ratios_for(r)
            out.append({'image': r['image'], **{k: round(v, 4) for k, v in d.items()}})
        except Exception as e:
            print('skip', r.get('image'), '->', e)

    if not out:
        raise SystemExit('no rows computed')

    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f'wrote {len(out)} rows -> {args.out}\n')

    print('quick sanity summary (mean / sd across all hands):')
    for k in ['hand_width_to_length', 'wrist_breadth_index', 'finger_to_palm',
              'ratio_2d_4d', 'metacarpal_to_phalanx']:
        vals = [r[k] for r in out]
        print(f'  {k:24s} mean={st.mean(vals):.3f}  sd={st.pstdev(vals):.3f}')


if __name__ == '__main__':
    main()
