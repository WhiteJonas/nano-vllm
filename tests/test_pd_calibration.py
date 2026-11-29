import unittest
from nanovllm.pd.calibration import CompletionCalibrator
from nanovllm.pd.shared_decode import DecodeBroker


class CalibrationTests(unittest.TestCase):
    def test_cold_start_rank_and_original_prediction(self):
        c = CompletionCalibrator()
        for i in range(9):
            e = c.estimate(str(i), 100, 1000)
            self.assertTrue(e['cold_start'])
            c.complete(str(i), 100 + i * 10)
        e = c.estimate('next', 200, 1000)
        self.assertEqual((e['correction'], e['upper']), (80, 280))
        c.complete('next', 300)
        self.assertEqual(c.scores[-1], 100)  # not 300 - calibrated 280
        with self.assertRaises(ValueError): c.complete('next', 300)

    def test_no_future_feedback_and_completion_order_window(self):
        c = CompletionCalibrator(alpha=.5, window=2)
        c.estimate('a', 100, 1000)
        self.assertEqual(c.estimate('b', 100, 1000)['samples'], 0)
        c.complete('b', 400)
        c.complete('a', 200)
        c.estimate('c', 100, 1000)
        c.complete('c', 150)
        self.assertEqual(list(c.scores), [100, 50])
        self.assertEqual(c.estimate('d', 10, 1000)['upper'], 110)

    def test_caps_and_invalid_feedback_are_not_consumed(self):
        c = CompletionCalibrator(alpha=.5)
        c.estimate('a', 100, 20)
        with self.assertRaises(ValueError): c.complete('a', 21)
        c.complete('a', 20)
        self.assertEqual(c.scores[-1], 0)
        self.assertEqual(c.estimate('b', 100, 20)['upper'], 20)
        with self.assertRaises(ValueError): c.estimate('b', 1, 20)

    def test_shared_broker_atomic_validation_and_feedback(self):
        b = DecodeBroker(100, 8)
        b.configure_calibration()
        with self.assertRaises(ValueError): b.calibrate(['a','b'], [10,-1], 256)
        self.assertEqual(b.calibration_snapshot()['pending'], 0)
        self.assertEqual(len(b.calibrate(['a','b'], [10,20], 256)), 2)
        b.calibration_complete('b', 40)
        b.calibration_complete('a', 30)
        state = b.calibration_snapshot()
        self.assertEqual(state['pending'], 0)
        self.assertEqual(state['scores'], [20,20])

if __name__ == '__main__': unittest.main()
