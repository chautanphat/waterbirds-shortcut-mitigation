"""Resolve the exact Spawrious inventory from mounted images or a streaming archive."""
import hashlib
from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import urllib.request
import zipfile

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def locate(frame, inputs, cache, download):
    cache.mkdir(parents=True, exist_ok=True)
    by_name = {Path(r.image_path).name:r for r in frame.itertuples()}
    assert len(by_name) == len(frame)
    files = {}
    for base in [cache, inputs]:
        for directory, _, names in os.walk(base):
            for name in by_name.keys() & set(names):
                if name in files:
                    continue
                path = Path(directory) / name
                # Full releases can contain other revisions with the same basename.
                if digest(path) == by_name[name].sha256:
                    files[name] = path.resolve()
            if len(files) == len(frame):
                break
        if len(files) == len(frame):
            break
    def accept(member, read):
        parts = PurePosixPath(member)
        row = by_name.get(parts.name)
        if row is None or parts.name in files:
            return
        raw = read()
        if hashlib.sha256(raw).hexdigest() != row.sha256:
            return
        dst = cache / row.image_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix('.partial')
        tmp.write_bytes(raw)
        tmp.replace(dst)
        files[parts.name] = dst.resolve()
        if len(files) % 1000 == 0:
            print('Verified images', len(files), flush=True)
    def consume_tar(stream):
        with tarfile.open(fileobj=stream, mode='r|*') as arc:
            for m in arc:
                if m.isfile():
                    accept(m.name, lambda: arc.extractfile(m).read())
                if len(files) == len(frame):
                    break
    if len(files) < len(frame):
        for directory, _, names in os.walk(inputs):
            for name in names:
                path = Path(directory) / name
                if name.lower().endswith('.zip'):
                    with zipfile.ZipFile(path) as arc:
                        for m in arc.infolist():
                            if not m.is_dir():
                                accept(m.filename, lambda: arc.read(m))
                elif name.lower().endswith(('.tar.gz','.tgz','.tar')) and ('spawrious' in name.lower() or 'm2m' in name.lower()):
                    with path.open('rb') as stream:
                        consume_tar(stream)
                if len(files) == len(frame):
                    break
            if len(files) == len(frame):
                break
    if len(files) < len(frame) and download:
        url = json.loads((SRC/'inventory_receipt.json').read_text())['upstream']['url']
        print('Streaming official M2M archive (up to 7.21 GB transfer).', flush=True)
        req = urllib.request.Request(url, headers={'User-Agent':'Spawrious-R6/1.0'})
        with urllib.request.urlopen(req, timeout=180) as stream:
            consume_tar(stream)
    if len(files) != len(frame):
        raise FileNotFoundError(f'{len(files)}/{len(frame)} verified. Attach the Spawrious M2M archive or selected PNG files and rerun.')
    out = frame.copy()
    out['path'] = [str(files[Path(p).name]) for p in frame.image_path]
    return out
