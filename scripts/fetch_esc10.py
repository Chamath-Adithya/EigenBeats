"""Download only ESC-10 audio, metadata and attribution from a fixed revision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import csv

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('destination', type=Path)
root = parser.parse_args().destination
(root / 'meta').mkdir(parents=True, exist_ok=True)
(root / 'audio').mkdir(exist_ok=True)
base = 'https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/'
def fetch(path):
    target = root / path
    if not target.exists():
        for attempt in range(3):
            try:
                with urlopen(base + path, timeout=30) as response:
                    data = response.read()
                target.write_bytes(data)
                break
            except OSError:
                if attempt == 2:
                    raise

for path in ['meta/esc50.csv', 'LICENSE']:
    fetch(path)
with (root / 'meta/esc50.csv').open() as file:
    paths = ['audio/' + row['filename'] for row in csv.DictReader(file) if row['esc10'] == 'True']
with ThreadPoolExecutor(max_workers=16) as pool:
    list(pool.map(fetch, paths))
