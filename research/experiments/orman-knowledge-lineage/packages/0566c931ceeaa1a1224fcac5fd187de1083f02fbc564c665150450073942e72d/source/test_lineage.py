import unittest
from run import *
class TestLineage(unittest.TestCase):
 def test_self(self):
  g={'x':node(1,'x',parents=('x',))};self.assertEqual(grounding(g),{'x':set()})
 def test_cycle(self):
  g={'x':node(1,'x',parents=('y',)),'y':node(1,'y',parents=('x',))};self.assertFalse(any(grounding(g).values()))
 def test_external(self):
  g={'a':node(1,'a','root',verified=True),'b':node(1,'b',parents=('a',))};self.assertEqual(grounding(g)['b'],{'root'});self.assertEqual(decisions(g)[0]['grounded_strict'],0)
 def test_and(self):
  g={'a':node(1,'a','a',verified=True),'b':node(1,'b','b',verified=True),'s':node(1,'s',parents=('a','b'))};self.assertEqual(grounding(g)['s'],{'a','b'});self.assertEqual(grounding(g,{'a'})['s'],set())
 def test_conflicting_sign(self):
  g={'a':node(1,'a','a',verified=True),'b':node(-1,'b',parents=('a',))};self.assertFalse(grounding(g)['b'])
 def test_alias(self):
  g={str(i):node(1,str(i),'same',verified=True) for i in range(20)};self.assertEqual(decisions(g)[0]['grounded_strict'],0)
 def test_unknown(self):
  g={'a':node(1,'a','a'),'b':node(1,'b',parents=('missing',))};self.assertFalse(any(grounding(g).values()))
 def test_paired_worlds(self):
  a,b=episode(1,0,'indistinguishable');self.assertEqual(a['graph_signature'],b['graph_signature']);self.assertEqual(a['pred'],b['pred']);self.assertNotEqual(a['truth'],b['truth'])
 def test_order(self):
  g={'a':node(1,'a','a',verified=True),'b':node(1,'b',parents=('a',)),'c':node(1,'c',parents=('b',))};self.assertEqual(grounding(g),grounding(dict(reversed(list(g.items())))))
 def test_revocation(self):
  rows=episode(1,0,'withdrawal');self.assertNotEqual(rows[0]['pred']['grounded_strict'],0);self.assertEqual(rows[1]['pred']['grounded_strict'],0);self.assertEqual(rows[2]['pred']['grounded_strict'],0);self.assertEqual(rows[0]['pred'],rows[3]['pred'])
if __name__=='__main__':unittest.main()
