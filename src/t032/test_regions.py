"""Technical intervention tests; these do not assert benchmark improvements."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import fitz
from PIL import Image

from .regions import (_option, allocate_visuals, extract_regions, fit_size_for_tokens,
                      geometry_features, image_tokens, predict_readability,
                      render_crop, render_plan)


class RegionInterventionTest(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parents[2]/'research/results/T032'
        root.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(prefix='regions-test-',dir=root)
        self.root=Path(self.temp.name)
        self.pdf=self.root/'synthetic.pdf'
        doc=fitz.open()
        for index in (1,2):
            page=doc.new_page(width=600,height=800)
            page.draw_rect(fitz.Rect(35,60,565,300),color=(0,0,0),fill=(1,.98,.9))
            page.insert_text((50,85),f'Page {index}: revenue in USD millions',fontsize=14)
            page.insert_text((50,130),'Region                2024          2025',fontsize=12)
            page.insert_text((50,180),f'North                 {100*index}           {160*index}',fontsize=12)
            page.insert_text((50,225),f'South                 {70*index}            {80*index}',fontsize=12)
            page.insert_text((50,680),f'Footer unique {index}',fontsize=10)
        doc.save(self.pdf);doc.close()
        self.candidates=extract_regions(self.pdf,[1,2],'What was North revenue in 2025?')
        # Add a known synthetic dependency solely to test allocation mechanics.
        # Real benchmark extraction never has this test geometry supplied.
        base={'page':1,'font_pt':12.,'score':2.,'links':[],
              'source':'synthetic_test','words':[]}
        regions=[{**base,'id':'test_number','bbox':[245.,145.,550.,245.],
                  'role':'table_body','text':'100 160 70 80'},
                 {**base,'id':'test_header','bbox':[40.,95.,550.,140.],
                  'role':'table_header','text':'Region 2024 2025'},
                 {**base,'id':'test_stub','bbox':[40.,145.,240.,245.],
                  'role':'row_labels','text':'North South'}]
        self.candidates['regions'].extend(regions)
        self.candidates['groups'].append({'id':'test_group','page':1,
                                         'members':[r['id'] for r in regions],
                                         'anchor':'test_number',
                                         'relation':'table_value_header_stub',
                                         'bbox':[40.,95.,550.,245.],'weight':2.})

    def tearDown(self):
        self.temp.cleanup()

    def test_quantization_and_processor_minimum(self):
        for allowance in (64,96,196,512,4096):
            for aspect in (.01,.2,.77,1.,4.,100.):
                w,h=fit_size_for_tokens(aspect*600,600,allowance)
                self.assertEqual(w%32,0);self.assertEqual(h%32,0)
                self.assertGreaterEqual(w*h,65536)
                self.assertLessEqual(image_tokens(w,h),allowance)
        with self.assertRaises(ValueError):
            fit_size_for_tokens(600,800,32)

    def test_minimum_grid_content_preserves_wide_and_near_square_geometry(self):
        # Same 64-token canvas as the original allocator. Real PDF clips fit
        # inside it; the grid must not stretch a wide header or near-square view.
        near_pdf=self.root/'near_square_source.pdf'
        doc=fitz.open()
        page=doc.new_page(width=705.08,height=540.)
        page.insert_text((40,70),'Original 705.08 by 540 source geometry',fontsize=14)
        doc.save(near_pdf);doc.close()
        fixtures=[('wide',[40.,100.,550.,125.],1024,64,self.pdf),
                  ('near_square',[0.,0.,705.08,540.],256,256,near_pdf)]
        for name,bbox,width,height,pdf in fixtures:
            with self.subTest(name=name):
                region={'id':name,'page':1,'bbox':bbox,'role':'text','font_pt':12.}
                option=_option(region,width,height)
                self.assertEqual(option['tokens'],64)
                self.assertEqual((option['width'],option['height']),(width,height))
                self.assertEqual(option['padding'],'centered_white_aspect_preserving')
                cw,ch=option['content_width'],option['content_height']
                source_ratio=(bbox[2]-bbox[0])/(bbox[3]-bbox[1])
                self.assertLess(abs(math.log((cw/ch)/source_ratio)),math.log(1.01))
                actual_scale=min(cw/(bbox[2]-bbox[0]),ch/(bbox[3]-bbox[1]))
                self.assertAlmostEqual(option['glyph_px'],12.*actual_scale,places=5)
                self.assertAlmostEqual(option['dpi'],72.*actual_scale,places=2)
                rendered=render_crop(pdf,1,bbox,width,height,self.root/(name+'.png'),
                                     content_width=cw,content_height=ch)
                box=rendered['content_box_pixels']
                self.assertEqual([box[2]-box[0],box[3]-box[1]],[cw,ch])
                self.assertEqual(box[:2],[(width-cw)//2,(height-ch)//2])
                self.assertEqual(rendered['visual_tokens'],64)
                with Image.open(rendered['path']) as image:
                    self.assertEqual(image.size,(width,height))
                    self.assertEqual(image.getpixel((0,0)),(255,255,255))

    def test_allocation_overviews_preserve_original_page_geometry(self):
        for arm in ('I','G','J'):
            plan=allocate_visuals(self.candidates,arm,2400)
            for overview in [i for i in plan['images'] if i['kind']=='overview']:
                bbox=overview['bbox']
                source_ratio=(bbox[2]-bbox[0])/(bbox[3]-bbox[1])
                content_ratio=overview['content_width']/overview['content_height']
                self.assertLess(abs(math.log(content_ratio/source_ratio)),math.log(1.01))
                self.assertEqual(overview['padding'],'centered_white_aspect_preserving')
                self.assertEqual(overview['tokens'],image_tokens(overview['width'],overview['height']))

    def test_all_arms_real_intervention_same_candidates_and_budget(self):
        model={'kind':'calibrated_logistic_test_fixture',
               'feature_names':['min_glyph_px','mean_glyph_px','coverage',
                                'n_members','mean_link_distance'],
               'coef':[.35,.05,0.,-.15,-.1],'intercept':-3.,
               'requires_full_coverage':True}
        hashes=[]
        for arm in ('I','G','J'):
            plan=allocate_visuals(self.candidates,arm,2400,readability_model=model)
            manifest=render_plan(self.pdf,plan,self.root/arm)
            hashes.append(manifest['candidate_sha256'])
            self.assertTrue(manifest['intervention_valid'])
            self.assertGreater(manifest['n_crops'],0)
            self.assertLessEqual(manifest['actual_visual_tokens'],2400)
            self.assertEqual(manifest['actual_visual_tokens'],manifest['estimated_visual_tokens'])
            self.assertEqual({i['page'] for i in manifest['images'] if i['kind']=='overview'},{1,2})
            if arm=='G':
                for crop in [i for i in manifest['images'] if i['kind']=='crop']:
                    self.assertEqual(crop['target_dpi'],manifest['uniform_target_dpi'])
                    self.assertEqual(crop['padding'],'centered_white_processor_minimum')
                    self.assertLessEqual(crop['content_width'],crop['width'])
                    self.assertLessEqual(crop['content_height'],crop['height'])
                    box=crop['content_box_pixels']
                    self.assertEqual(box[2]-box[0],crop['content_width'])
                    self.assertEqual(box[3]-box[1],crop['content_height'])
            for image in manifest['images']:
                with Image.open(image['path']) as im:
                    self.assertEqual(im.size,(image['width'],image['height']))
                self.assertIn(f"Page {image['page']}",image['label'])
                self.assertEqual(len(image['source_pixels_sha256']),64)
                self.assertGreaterEqual(image['source_render_dpi'],150.)
        self.assertEqual(len(set(hashes)),1)
        first=json.loads((self.root/'J/manifest.json').read_text())
        overviews={i['page']:i for i in first['images'] if i['kind']=='overview'}
        self.assertNotEqual(overviews[1]['pixels_sha256'],overviews[2]['pixels_sha256'])

    def test_incomplete_dependency_and_bad_input_rejected(self):
        group=self.candidates['groups'][-1]
        by_id={r['id']:r for r in self.candidates['regions']}
        options={'test_number':{'glyph_px':20.},
                 'test_header':{'glyph_px':3.,'is_overview':True}}
        features=geometry_features(group,by_id,options)
        self.assertAlmostEqual(features['coverage'],1/3)
        self.assertEqual(features['min_glyph_px'],0.)
        self.assertEqual(predict_readability(features,{
            'feature_names':['min_glyph_px'],'coef':[1.], 'intercept':100.,
            'requires_full_coverage':True}),0.)
        with self.assertRaises(ValueError):
            extract_regions(self.pdf,[0],'question')
        with self.assertRaises(ValueError):
            allocate_visuals(self.candidates,'J',128)
        plan=allocate_visuals(self.candidates,'J',2400)
        plan['images'][0]['page']=3
        with self.assertRaises(ValueError):
            render_plan(self.pdf,plan,self.root/'bad-page')
        plan=allocate_visuals(self.candidates,'J',2400)
        plan['budget_tokens']=1
        with self.assertRaises(AssertionError):
            render_plan(self.pdf,plan,self.root/'bad-budget')


if __name__=='__main__':
    unittest.main()
