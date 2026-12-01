"""Validate COCO dataset files and split consistency without creating new splits.

Examples:
  python tools/validate_coco_dataset.py --root data/WildBerry \
      --splits train val --classes bilberries cloudberries crowberries lingonberries
  python tools/validate_coco_dataset.py --root data/Field-Blueberry \
      --splits train val test --classes blueberry
"""

import argparse
import json
import os
from collections import Counter


def read_split(root, split):
    ann_path = os.path.join(root, 'annotations', f'instances_{split}.json')
    image_root = os.path.join(root, 'images', split)
    if not os.path.isfile(ann_path):
        raise FileNotFoundError(f'Missing annotation file: {ann_path}')
    if not os.path.isdir(image_root):
        raise FileNotFoundError(f'Missing image directory: {image_root}')
    with open(ann_path, 'r', encoding='utf-8') as stream:
        coco = json.load(stream)
    for key in ('images', 'annotations', 'categories'):
        if key not in coco:
            raise ValueError(f'{ann_path} is missing COCO key: {key}')
    image_ids = [item['id'] for item in coco['images']]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError(f'Duplicate image IDs in {ann_path}')
    file_names = [item['file_name'] for item in coco['images']]
    if len(file_names) != len(set(file_names)):
        raise ValueError(f'Duplicate file_name entries in {ann_path}')

    missing = []
    for file_name in file_names:
        path = os.path.join(image_root, file_name.replace('\\', os.sep))
        if not os.path.isfile(path):
            missing.append(path)
            if len(missing) >= 5:
                break
    if missing:
        raise FileNotFoundError(
            f'{len(missing)} or more image files are missing for split={split}; '
            f'first missing: {missing[0]}'
        )

    category_names = [item['name'] for item in coco['categories']]
    if len(category_names) != len(set(category_names)):
        raise ValueError(f'Duplicate category names in {ann_path}')
    category_id_list = [item['id'] for item in coco['categories']]
    if len(category_id_list) != len(set(category_id_list)):
        raise ValueError(f'Duplicate category IDs in {ann_path}')
    category_ids = set(category_id_list)
    annotation_image_ids = {item['image_id'] for item in coco['annotations']}
    if not annotation_image_ids.issubset(set(image_ids)):
        raise ValueError(f'Annotations in {ann_path} reference image IDs absent from its images list')
    annotation_category_ids = {item['category_id'] for item in coco['annotations']}
    if not annotation_category_ids.issubset(category_ids):
        raise ValueError(f'Annotations in {ann_path} reference undefined category IDs')
    return coco, set(image_ids), set(file_names), category_names


def main():
    parser = argparse.ArgumentParser(description='Validate COCO train/val/test partitions.')
    parser.add_argument('--root', required=True, help='Dataset root containing annotations/ and images/')
    parser.add_argument('--splits', nargs='+', default=['train', 'val'])
    parser.add_argument('--classes', nargs='+', required=True, help='Expected category names in order')
    args = parser.parse_args()

    if len(args.splits) not in (2, 3):
        parser.error('Provide two splits (train val) or three splits (train val test).')

    split_data = {}
    for split in args.splits:
        coco, ids, names, category_names = read_split(args.root, split)
        if set(category_names) != set(args.classes):
            raise ValueError(
                f'{split}: category names {category_names} do not match expected {args.classes}'
            )
        split_data[split] = (coco, ids, names)
        counts = Counter(annotation['category_id'] for annotation in coco['annotations'])
        print(
            f'[OK] {split}: images={len(coco["images"])}, '
            f'annotations={len(coco["annotations"])}, category_counts={dict(sorted(counts.items()))}'
        )

    for index, left in enumerate(args.splits):
        for right in args.splits[index + 1:]:
            left_ids = split_data[left][1]
            right_ids = split_data[right][1]
            id_overlap = left_ids.intersection(right_ids)
            if id_overlap:
                raise ValueError(
                    f'Image-ID leakage between {left} and {right}: '
                    f'{len(id_overlap)} overlapping IDs'
                )


    print('[OK] COCO files, image paths, category IDs/names, and split image IDs are valid.')
    print('Note: This utility validates existing splits; it does not create or alter dataset partitions.')


if __name__ == '__main__':
    main()
