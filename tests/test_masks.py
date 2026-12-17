import unittest
import cv2
import numpy as np
from preprocessing.pipeline import preprocess
from models.lcc.largest_component import largest_component


class MaskTests(unittest.TestCase):
    def test_strict_threshold_on_constant(self):
        self.assertFalse(preprocess(np.full((80,80,3),110,np.uint8)).any())

    def test_eight_connectivity_and_area(self):
        mask = np.zeros((8,8), np.uint8)
        mask[0,0] = mask[1,1] = mask[6,6] = 255
        result, count = largest_component(mask)
        self.assertEqual((count,result.box,result.normalized_area),(2,(0,0,2,2),2/64))
