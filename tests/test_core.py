"""Optional later smoke tests; never imports or downloads real data."""
import unittest
import numpy as np
import torch
from models import Generator,Discriminator
from metrics import jsd,mutual_information,Metrics
from collections import Counter
from privacy import epsilon,private_real_gradient

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.neighbors=[[1],[2],[0]]
        self.x=np.zeros((3,5),dtype=np.float32)
    def test_hard_mask_and_gradients(self):
        g=Generator(self.x,self.neighbors)
        cond={"start":0,"length":5,"hour":[0]*4,"day":[0]*4}
        seq,log,valid=g.generate([cond])
        self.assertEqual(seq,[[0,1,2,0,1]])
        self.assertTrue(valid.item())
        log.sum().backward()
        self.assertIsNotNone(g.gat1.linear.weight.grad)
    def test_dead_end(self):
        g=Generator(self.x,[[1],[],[0]])
        cond={"start":0,"length":5,"hour":[0]*4,"day":[0]*4}
        _,_,valid=g.generate([cond])
        self.assertFalse(valid.item())
    def test_private_gradient_empty(self):
        d=Discriminator(3)
        private_real_gradient(d,[],64,1.0)
        self.assertTrue(all(p.grad is not None for p in d.parameters()))
    def test_accounting(self):
        self.assertGreater(epsilon(.002,2.,500,1e-6),epsilon(.002,4.,500,1e-6))
    def test_metrics(self):
        self.assertAlmostEqual(jsd(Counter({0:2}),Counter({0:1})),0)
        self.assertAlmostEqual(mutual_information([[0,1]],[[0,1]]),np.log(2))
        m=Metrics({"segments":[{"xy":[[0,0],[1000,0]],"length":1000},{"xy":[[1000,0],[2000,0]],"length":1000}],"neighbors":[[1],[]]})
        self.assertEqual(m.itr([[0,1]]),0)
        self.assertEqual(m.itr([[1,0]]),100)
        self.assertEqual(m.hd([0,1],[0,1]),0)
if __name__=="__main__":unittest.main()
