"""Regression for literal Unicode line separators in full-prompt JSONL."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/qwen25_overnight.py'
spec = importlib.util.spec_from_file_location('qwen25_overnight', SCRIPT)
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


class JsonlRecordsTest(unittest.TestCase):
    def test_unicode_separators_are_part_of_prompt(self):
        expected = [{'prompt': 'a\u0085b\u2028c\u2029d\n下一行'}, {'target': 42}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'rows.jsonl'
            path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in expected), encoding='utf-8')
            self.assertEqual(pipeline.rows(path), expected)

    def test_corrupt_record_is_not_silently_dropped(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'rows.jsonl'
            path.write_text('{"prompt": "unfinished\n', encoding='utf-8')
            with self.assertRaises(json.JSONDecodeError):
                pipeline.rows(path)


if __name__ == '__main__':
    unittest.main()
