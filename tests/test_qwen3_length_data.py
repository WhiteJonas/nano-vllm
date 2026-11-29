import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('prepare_lengths',
    Path(__file__).resolve().parents[1] / 'scripts/prepare_qwen3_length.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class DataTests(unittest.TestCase):
    def sample(self):
        return dict(conversations=[dict(from_='human')], metadata={})

    def row(self):
        return {'conversations': [{'from':'human','value':'question'},
                                  {'from':'gpt','value':'<think>reason</think>answer'}],
                'metadata': {'finish_reason':'stop', 'usage':
                             {'prompt_tokens':3,'completion_tokens':10,'total_tokens':13}}}

    def test_uses_usage_not_answer_length(self):
        self.assertEqual(m.extract(self.row()), ('question', 10, 3, True))

    def test_truncation_and_bad_usage_rejected(self):
        row = self.row()
        row['metadata']['finish_reason'] = 'length'
        with self.assertRaisesRegex(ValueError, 'unfinished'):
            m.extract(row)
        row['metadata']['finish_reason'] = 'stop'
        row['metadata']['usage']['total_tokens'] = 20
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            m.extract(row)

    def test_multi_turn_not_silently_flattened(self):
        row = self.row()
        row['conversations'].append({'from':'human','value':'another'})
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            m.extract(row)


if __name__ == '__main__':
    unittest.main()
