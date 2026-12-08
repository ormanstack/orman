import unittest
from language_data import bank,training,ARMS,LEX
from composition_data import bank as original, NOVEL
from probe_bank import norm,tokens
from transfer_data import natural_arrays
class LanguageTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.b=bank();cls.rows={a:training(cls.b['train'],a) for a in ARMS}
 def test_control(self):
  self.assertEqual(self.rows['B'],[r for c in original()['train'] for r in c['rows']])
 def test_equal_abstract_examples(self):
  for arm,rows in self.rows.items():
   self.assertEqual([(r['id'],len(r['target'])) for r in rows],[(r['id'],len(r['target'])) for r in self.rows['B']]); natural_arrays(rows)
   for i in range(0,len(rows),4):
    a,b,m,r=rows[i:i+4];value=lambda z:[z['values'][t[0]] for t in z['target']]
    self.assertEqual(value(a)+value(b),value(m));self.assertEqual(value(m)[::-1],value(r))
 def test_no_syntax_leak(self):
  for rows in self.rows.values():
   train={norm(w) for r in rows for w in tokens(r['turns'][-1]['text'])}
   self.assertFalse(train&{'nedir','ardından','sonra','ücret','ayrıca'})
 def test_novel_lex(self):
  for rows in self.rows.values():
   train={norm(w) for r in rows for w in r['words']};self.assertFalse(train & set(map(norm,sum(NOVEL,[]))))
 def test_held_contexts(self):
  held=[c for g,cs in self.b.items() if g!='train' for c in cs];facts=[c['rows'][0]['turns'][0]['text'] for c in held];self.assertEqual(len(facts),len(set(facts)))
  key=lambda t:tuple(sorted(norm(f.strip('. ')) for f in t.split('. ')))
  for rows in self.rows.values():self.assertFalse(set(map(key,facts)) & {key(r['turns'][0]['text']) for r in rows})
 def test_new_targets(self):
  for g in ('fresh_language','fresh_language_words'):
   self.assertEqual(len(self.b[g]),48);rows=[r for c in self.b[g] for r in c['rows']];natural_arrays(rows)
   for r in rows:
    qstart=len(r['words'])-len(tokens(r['turns'][-1]['text']));self.assertTrue(all(r['spans'][t[0]][1]<qstart for t in r['target']))
