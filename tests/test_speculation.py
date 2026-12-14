"""Small finite laws make the proof falsifiable without a GPU."""
from fractions import Fraction as F
from itertools import product
import unittest

from inference_lab.speculation import exact_sequences, greedy_sequences, split_mass


def direct(target, limit, eos=None, prefix=()):
    if len(prefix) == limit or (prefix and prefix[-1] == eos):
        return {prefix: F(1)}
    return {sequence: p * probability
            for i, p in enumerate(target(prefix)) if p
            for sequence, probability in direct(target, limit, eos, prefix+(i,)).items()}


class ExactOracle(unittest.TestCase):
    def test_every_pair_on_simplex(self):
        points = [tuple(F(n, 4) for n in row)
                  for row in product(range(5), repeat=3) if sum(row) == 4]
        self.assertEqual(len(points)**2, 225)
        for p, q in product(points, repeat=2):
            keep, replace = split_mass(p, q)
            reject = 1 - sum(keep)
            self.assertEqual(reject, sum(abs(x-y) for x,y in zip(p,q))/2)
            self.assertEqual(replace is None, p == q)
            if replace is not None:
                self.assertEqual(sum(replace), 1)
                self.assertEqual(tuple(a+reject*b for a,b in zip(keep,replace)), p)

    def test_conditional_law_with_stopping(self):
        laws = [(0,F(1,4),F(3,4)), (1,0,0), (F(1,3),)*3, (0,1,0)]
        for t, d in product(range(4),repeat=2):
            def p(prefix): return laws[(sum(prefix)+2*len(prefix)+t)%4]
            def q(prefix): return laws[(sum(prefix)+len(prefix)+d)%4]
            for k, eos in product((0,1,2,5), (None,2)):
                got = exact_sequences(p,q,4,k,eos)
                self.assertEqual(got, direct(p,4,eos))
                self.assertEqual(sum(got.values()), 1)

    def test_greedy_truncation_and_correction(self):
        def target(prefix): return (F(1,2),F(1,2)) if len(prefix)<3 else (0,1)
        for k in (0,1,3,8):
            for draft in (target,lambda _: (1,0),lambda _: (0,1)):
                for limit in range(9):
                    got, trace = greedy_sequences(target,draft,limit,k)
                    self.assertEqual(got, ((0,)*3+(1,)*5)[:limit])
                    self.assertEqual(len(got), len(trace)+sum(accepted for _,accepted in trace))
                    self.assertTrue(all(0<=a<=n<=k for n,a in trace))
                    stopped,_=greedy_sequences(target,draft,limit,k,eos=1)
                    self.assertEqual(stopped, (0,0,0,1)[:limit])

    def test_invalid_laws(self):
        for p,q in (((),()),((1,),(1,0)),((-1,2),(1,0)),((0,0),(1,0))):
            with self.assertRaises(ValueError):
                split_mass(p,q)
