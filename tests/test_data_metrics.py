import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from tamper_detection.data import generate,load_config,read_manifest,validate_manifest,cord_fields,sroie_fields
from tamper_detection.metrics import classification,PixelHistogram

class Tests(unittest.TestCase):
    def test_adapters(self):
        im=Image.new("RGB",(100,100))
        sample={"image":im,"ground_truth":{"valid_line":[{"category":"total.total_price","words":[{"text":"12.50","quad":{"x1":10,"y1":10,"x2":60,"y2":10,"x3":60,"y3":25,"x4":10,"y4":25}}]}]}}
        self.assertEqual(cord_fields(sample)[0][0]["text"],"12.50")
        sample={"image":im,"entities":{"date":"12/12/2026","total":"12.50"},"words":["Date: 12/12/2026","12.50"],"bboxes":[[1,1,90,15],[10,30,50,45]]}
        self.assertEqual({f["type"] for f in sroie_fields(sample)[0]},{"amount","date"})
    def test_metrics(self):
        y=[0,0,1,1];p=[.1,.2,.8,.9]
        r=classification(y,p)
        self.assertEqual(r["f1"],1);self.assertEqual(r["auc"],1)
        h=PixelHistogram(100);h.add(y,p)
        self.assertAlmostEqual(h.metrics(.5)["f1"],1);self.assertAlmostEqual(h.metrics(.5)["auc"],1)
        self.assertIsNone(classification([0,0],[.1,.2])["auc"])
    def test_generator(self):
        cfg=load_config("configs/config.yaml");cfg["data"]["mode"]="mock"
        with tempfile.TemporaryDirectory() as tmp:
            path=generate(tmp,cfg,mock_count=60)
            rows=read_manifest(path);validate_manifest(path)
            self.assertTrue(any(r["method"]=="B" for r in rows))
            self.assertTrue(any(r["method"]=="A" for r in rows))
            self.assertTrue(any(r["field_type"]=="date" for r in rows))
            for r in rows:
                with Image.open(path.parent/r["mask"]) as m:
                    self.assertEqual(int(np.count_nonzero(np.asarray(m))),r["positive_pixels"])
                    self.assertTrue(set(np.unique(np.asarray(m)))<={0,255})
                with Image.open(path.parent/r["image"]) as im:self.assertEqual(im.size,m.size)
if __name__=="__main__":unittest.main()
