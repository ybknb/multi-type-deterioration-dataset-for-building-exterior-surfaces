# -*- coding: utf-8 -*-
"""Dataset audit: image, label and instance counts, orphan labels, MD5 duplicates and cross-split overlap.

Usage:
    python check_dataset.py --root G:/alldate
"""
import argparse
import hashlib
import os
from collections import Counter

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
SPLITS = ('train', 'val', 'test')


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def scan(root, split):
    idir = os.path.join(root, split, 'images')
    ldir = os.path.join(root, split, 'labels')
    imgs = {os.path.splitext(n)[0]: os.path.join(idir, n)
            for n in os.listdir(idir) if os.path.splitext(n)[1].lower() in IMG_EXT}
    lbls = {os.path.splitext(n)[0]: os.path.join(ldir, n)
            for n in os.listdir(ldir) if n.lower().endswith('.txt')}
    orphan = sorted(set(lbls) - set(imgs))
    unlabeled = sorted(set(imgs) - set(lbls))
    cnt, boxes = Counter(), 0
    for lp in lbls.values():
        with open(lp, encoding='utf-8', errors='ignore') as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 5:
                    cnt[int(float(parts[0]))] += 1
                    boxes += 1
    return imgs, lbls, orphan, unlabeled, cnt, boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='G:/alldate', help='dataset root directory')
    args = ap.parse_args()

    hashes = {}
    for s in SPLITS:
        imgs, lbls, orphan, unlabeled, cnt, boxes = scan(args.root, s)
        hs = [md5(p) for p in imgs.values()]
        hashes[s] = set(hs)
        print('[%s] images=%d labels=%d orphan_labels=%d unlabeled_images=%d boxes=%d'
              % (s, len(imgs), len(lbls), len(orphan), len(unlabeled), boxes))
        print('   per-class:', dict(sorted(cnt.items())))
        print('   unique_md5=%d duplicates=%d' % (len(set(hs)), len(hs) - len(set(hs))))

    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        inter = len(hashes[a] & hashes[b])
        base = min(len(hashes[a]), len(hashes[b]))
        print('overlap %s^%s unique=%d (%.1f%% of smaller set)' % (a, b, inter, 100.0 * inter / max(1, base)))


if __name__ == '__main__':
    main()
