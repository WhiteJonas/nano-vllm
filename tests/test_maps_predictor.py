import importlib.util
from pathlib import Path
import sys
import unittest

spec = importlib.util.spec_from_file_location('maps_predictor_core',
    Path(__file__).resolve().parents[1] / 'nanovllm/prediction/maps_predictor.py')
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)


class MapsTests(unittest.TestCase):
    def test_finite_sample_rank_and_cold_start(self):
        c = m.UpperBoundCalibrator(alpha=.1)
        for error in range(8):
            c.observe(100, 100 + error)
        self.assertEqual(c.upper(100), float('inf'))
        c.observe(100, 140)
        self.assertEqual(c.upper(100), 140)  # ceil(10*.9)=9, not interpolated q90

    def test_one_sided_and_eviction(self):
        c = m.UpperBoundCalibrator(alpha=.5, window_size=2)
        c.observe(10, 100)
        c.observe(100, 10)
        c.observe(10, 12)
        self.assertEqual(list(c.scores), [0, 2])
        self.assertEqual(c.upper(7), 9)

    def test_completion_feedback_uses_raw_prediction(self):
        p = m.MapsPredictor(lambda _: '200')
        e = p.estimate('hello', output_cap=100)
        self.assertEqual((e.predicted, e.upper, e.cold_start), (200, 100, True))
        p.observe_completion(e, 90)
        self.assertEqual(list(p.calibrator.scores), [0])

    def test_bad_numeric_outputs(self):
        for text in ('about 100', '-1', '3.5', '100 tokens', '', 'NaN'):
            with self.assertRaises(ValueError):
                m.parse_prediction(text)

    def test_max_label_and_censoring(self):
        rows = [dict(model='a', temperature=t, output_tokens=n, finish_reason='eos')
                for t, n in [(0, 10), (.3, 100)]]
        self.assertEqual(m.training_target(rows), 100)
        rows[1]['finish_reason'] = 'length'
        with self.assertRaises(ValueError):
            m.training_target(rows)

    def test_answer_only_loss_and_context(self):
        class Tokenizer:
            eos_token_id = 999
            def encode(self, text, add_special_tokens):
                return ([998] if add_special_tokens else []) + list(text.encode())
        e = m.training_example(Tokenizer(), 'hello', 123, 1000)
        self.assertEqual([v for v in e['labels'] if v != -100], [49, 50, 51, 999])
        with self.assertRaises(ValueError):
            m.training_example(Tokenizer(), 'hello', 123, 10)

    def test_sequence_adapter_ignores_generated_tokens(self):
        class Tokenizer:
            def decode(self, ids, skip_special_tokens):
                self.ids = ids
                return 'hello'
        class Seq:
            token_ids, num_prompt_tokens = [1, 2, 3, 4], 2
        tokenizer = Tokenizer()
        p = m.MapsPredictor(lambda _: '12', serving_tokenizer=tokenizer)
        self.assertEqual(p.predict(Seq()), 12)
        self.assertEqual(tokenizer.ids, [1, 2])


if __name__ == '__main__':
    unittest.main()
