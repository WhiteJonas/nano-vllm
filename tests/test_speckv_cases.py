import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("speckv_cases",Path(__file__).resolve().parents[1]/"benchmarks/speckv_cases.py")
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)


class CharacterTokenizer:
    def encode(self,text,**kwargs):return list(map(ord,text))
    def decode(self,ids,**kwargs):return "".join(map(chr,ids))
    def apply_chat_template(self,messages,**kwargs):return "USER\n"+messages[0]["content"]+"\nASSISTANT\n"


class CaseTests(unittest.TestCase):
    def test_exact_lengths_spans_and_reproducibility(self):
        for depth in (0.1,0.5,0.9):
            for count in (1,2):
                c=cases.retrieval_case(CharacterTokenizer(),length=4096,depth=depth,count=count,seed=11)
                self.assertEqual(c,cases.retrieval_case(CharacterTokenizer(),length=4096,depth=depth,count=count,seed=11))
                self.assertEqual(len(c['prompt_token_ids']),4096)
                for span in c['needle_spans']:
                    code=c['expected_codes'][span['answer_index']]
                    text=CharacterTokenizer().decode(c['prompt_token_ids'][span['start']:span['end']])
                    self.assertIn(code,text)
                    self.assertEqual(c['prompt_text'].count(code),1)

    def test_grading_order_extras_and_digit_boundaries(self):
        self.assertTrue(cases.grade_codes('Code: 12345678',['12345678'])['exact_codes'])
        for text in ('012345678','123456789','12345678, 87654321','87654321'):
            self.assertFalse(cases.grade_codes(text,['12345678'])['exact_codes'])
        g=cases.grade_codes('87654321,12345678',['12345678','87654321'])
        self.assertFalse(g['exact_codes'])
        self.assertEqual(g['answer_coverage'],1)


if __name__=='__main__':unittest.main()
