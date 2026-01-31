#!/usr/bin/env python3
# create_data_yaml.py
import yaml
from pathlib import Path

def create(data_split_folder='dataset_split', out='data.yaml', names=None):
    p = Path(data_split_folder)
    train = str((p / 'train' / 'images').resolve())
    val = str((p / 'val' / 'images').resolve())
    test = str((p / 'test' / 'images').resolve())
    if names is None:
        # По умолчанию одна метка: "book"
        names = {0: 'book'}
    data = {
        'names': names,
        'nc': len(names),
        'train': train,
        'val': val,
        'test': test
    }
    with open(out, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, sort_keys=False)
    print("Wrote", out)

if __name__ == '__main__':
    create()
