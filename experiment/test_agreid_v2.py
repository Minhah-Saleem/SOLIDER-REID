"""Known-answer AG-ReID.v2 parser, protocol, cohesion and cache checks."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from agreid_v2_data import parse_image,rank_one,evaluate,cohesion,selected_indices,paired_intervals
from checkpoint_utils import cache_valid
from agreid_v2_report import feature_health


class AGReIDTests(unittest.TestCase):
    def test_full_identity_is_preserved_including_timestamp_and_altitude(self):
        first = parse_image(Path('P0001T03220A1')/'P0001T03220A1C0F00061.jpg')
        second = parse_image(Path('P0001T03241A2')/'P0001T03241A2C3F00101.jpg')
        self.assertEqual(first['identity'],'P0001T03220A1')
        self.assertNotEqual(first['identity'],second['identity'])
        self.assertEqual(second['camera'],3)

    def test_real_Z_suffix_images_are_not_dropped(self):
        row = parse_image(Path('P0431T04051A2')/'P0431T04051A2C2F25921Z.jpg')
        self.assertEqual(row['identity'],'P0431T04051A2')
        self.assertEqual(row['frame'],25921)
        self.assertEqual(row['filename_suffix'],'Z')

    def test_mismatched_folder_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'mismatch'):
            parse_image(Path('P0001T03220A1')/'P0002T03220A1C0F00061.jpg')

    def test_known_retrieval_AP(self):
        result = rank_one(np.array([.1,.2,.3]),np.array(['a','b','a']),'a')
        self.assertAlmostEqual(result['AP'],(1+2/3)/2)
        self.assertEqual(result['rank1'],1.)
        self.assertAlmostEqual(result['identity_margin'],.1)
        self.assertIsNone(rank_one(np.array([.1]),np.array(['b']),'a'))

    def test_cross_view_protocol_does_not_use_same_camera_self_match(self):
        records = [
            {'split':'query','identity':'a','camera':0,'altitude':0,'path':'q_a'},
            {'split':'query','identity':'b','camera':2,'altitude':0,'path':'q_b'},
            {'split':'gallery','identity':'a','camera':0,'altitude':0,'path':'g_a0'},
            {'split':'gallery','identity':'a','camera':2,'altitude':0,'path':'g_a2'},
            {'split':'gallery','identity':'b','camera':0,'altitude':0,'path':'g_b0'},
            {'split':'gallery','identity':'b','camera':2,'altitude':0,'path':'g_b2'}]
        features = np.array([[1,0],[0,1],[1,0],[0,1],[0,1],[1,0]],np.float32)
        summary,rows,people = evaluate(features,records,block_size=1)
        self.assertEqual(summary['aerial_to_ground']['rank1'],0.)
        self.assertEqual(summary['ground_to_aerial']['rank1'],1.)
        self.assertEqual(summary['aerial_to_ground']['gallery'],2)
        self.assertTrue(all(r['top1_gallery_path']!='g_a0' for r in rows if r['protocol']=='aerial_to_ground'))

    def test_exact_cohesion_and_camera_balancing(self):
        x = np.array([[1,0],[1,0],[0,1],[0,-1],[-1,0]],np.float32)
        records = [{'identity':i,'camera':c} for i,c in [('a',0),('a',0),('a',2),('b',0),('b',2)]]
        stats = {r['identity']:r for r in cohesion(x,records)}
        self.assertEqual(stats['a']['within_median'],1.)
        self.assertAlmostEqual(stats['a']['within_mean'],2/3)
        self.assertEqual(stats['a']['camera_balanced_cross_view_mean'],1.)
        self.assertEqual(stats['a']['images'],3)

    def test_plot_samples_include_each_camera_and_are_repeatable(self):
        records = [{'identity':'a','camera':camera,'frame':frame,'split':'gallery','path':str((camera,frame))}
                   for camera in (0,2,3) for frame in range(10)]
        selected = selected_indices(records,['a'],9)
        self.assertEqual(len(selected),9)
        self.assertEqual({records[i]['camera'] for i in selected},{0,2,3})
        self.assertEqual(selected,selected_indices(records,['a'],9))
        self.assertEqual([records[i]['frame'] for i in selected[:3]],[0,4,9])

    def test_same_person_delta_intervals(self):
        first = [{'identity':i,'AP':.8,'rank1':1.} for i in ('a','b','c')]
        second = [{'identity':i,'AP':.6,'rank1':0.} for i in ('a','b','c')]
        result = paired_intervals(first,second)
        self.assertAlmostEqual(result['AP']['first_minus_second_pp'],20.)
        self.assertAlmostEqual(result['rank1']['CI95_low_pp'],100.)

    def test_constant_features_produce_explicit_collapse_diagnostic(self):
        x = np.zeros((10,768),np.float32);x[:,0]=1
        stats,eigen,distances = feature_health(x,np.ones(10),np.arange(10))
        self.assertEqual(stats['effective_centered_rank'],0.)
        self.assertEqual(stats['sample_total_variance'],0.)
        self.assertTrue(np.all(distances==0))

    def test_only_fully_committed_finite_caches_are_reused(self):
        with tempfile.TemporaryDirectory(prefix='agreid_cache_test_') as directory:
            root = Path(directory)
            self.assertEqual(root.resolve().parent,Path(tempfile.gettempdir()).resolve())
            for name,values in [('features',np.ones((3,768),np.float32)),('raw_norms',np.ones(3)),('image_sizes',np.ones((3,2)))]:
                np.save(root/(name+'.npy'),values)
            (root/'status.json').write_text(json.dumps({'completed_rows':2,'complete':False}),encoding='utf-8')
            self.assertFalse(cache_valid(root,[{}, {}, {}]))
            (root/'status.json').write_text(json.dumps({'completed_rows':3,'complete':True}),encoding='utf-8')
            self.assertTrue(cache_valid(root,[{}, {}, {}]))
            np.save(root/'features.npy',np.full((3,768),np.nan))
            self.assertFalse(cache_valid(root,[{}, {}, {}]))


if __name__=='__main__':
    with threadpool_limits(limits=4):
        unittest.main()
