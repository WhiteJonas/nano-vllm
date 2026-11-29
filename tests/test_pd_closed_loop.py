import time
import unittest
from nanovllm.pd.shared_decode import DecodeBroker

class ClosedLoopTests(unittest.TestCase):
    def test_refill_one_per_completion_and_drain(self):
        for limit in (8,16,32):
            b=DecodeBroker(1024,8)
            cases=[dict(id=str(i),prompt_token_ids=[1]*(20 if i%2 else 300)) for i in range(70)]
            b.configure_client(cases,limit,'length-split',256,time.perf_counter())
            submitted=[]
            while True:
                for p in range(4):
                    new,done=b.client_poll(p)
                    for r in new:
                        self.assertEqual(p<2,len(r['prompt_token_ids'])<256)
                    submitted.extend(new)
                if not submitted:break
                before=b.client_snapshot()
                b.client_complete([submitted.pop(0)['id']])
                after=b.client_snapshot()
                self.assertEqual(after['outstanding'],min(limit,70-after['completed']))
            state=b.client_snapshot()
            self.assertEqual(state['completed'],70)
            self.assertEqual(state['outstanding'],0)
            self.assertEqual(sum(e['kind']=='submit' for e in state['events']),70)
            self.assertTrue(all(e['outstanding']<=limit for e in state['events']))
            with self.assertRaises(ValueError):b.client_complete(['0'])
