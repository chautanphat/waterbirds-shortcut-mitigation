"""CPU regression tests on synthetic source assets; not historical image reconstruction evidence."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
import render_core as core
from reconstruct_roadvehicles import safe,split_audit,HERE
import pandas as pd

class ReplayTests(unittest.TestCase):
    def test_recorded_anchor_replays_random_draw_order(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder); rng=np.random.default_rng(19)
            Image.fromarray(rng.integers(0,256,(256,256,3),dtype=np.uint8)).save(p/'bg.png')
            rgba=rng.integers(0,256,(73,141,4),dtype=np.uint8); rgba[:,:,3]=0; rgba[8:-8,5:-5,3]=255
            Image.fromarray(rgba).save(p/'fg.png')
            for seed in [42,1000042,2000042]:
                original=core.composite_single_image(p/'fg.png',p/'bg.png',(31,244),p/'original.jpg',np.random.default_rng(seed))
                anchor=tuple(original['placement_anchor'])
                replay=core.composite_single_image(p/'fg.png',p/'bg.png',anchor,p/'replay.jpg',np.random.default_rng(seed),replay_placement_anchor=anchor)
                self.assertEqual(original['output_sha256'],replay['output_sha256'])
                self.assertEqual(original['shadow_parameters'],replay['shadow_parameters'])

    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): safe(Path(d),'../escape.jpg')

    def test_source_leakage_rejected(self):
        m=pd.read_csv(HERE/'composite_recipe.csv',dtype={'foreground_source_image_id':str})
        tr=m.index[m.split.eq('train')][0]; te=m.index[m.split.eq('test')][0]
        m.loc[te,'foreground_source_image_id']=m.loc[tr,'foreground_source_image_id']
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'leakage'): split_audit(m,Path(d)/'split.csv')

if __name__=='__main__': unittest.main()
