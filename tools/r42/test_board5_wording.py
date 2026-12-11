"""Round-5 wording of a link-2 registration is opt-in; the round-4 wording is unchanged."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_ab  # noqa: E402


class Wording(unittest.TestCase):
    def tearDown(self):
        board_ab.WORDING = 'round4'

    def test_default_is_round4_text(self):
        w = board_ab.link2_wording('ab-x', 'suite', 'original')
        self.assertIn('the same compiled code as the round-3 candidate', w['hypothesis'])

    def test_round5_text(self):
        board_ab.WORDING = 'round5'
        for suite in ('original', 'xl'):
            for kind in ('identity', 'suite'):
                w = board_ab.link2_wording('ab-y', kind, suite)
                self.assertIn('round-5 software tree', w['hypothesis'])
                self.assertNotIn('same compiled code', w['hypothesis'])
                self.assertEqual(set(w), {'hypothesis', 'competing_explanations', 'expected_counter_changes',
                                          'expected_observations'})
                self.assertTrue(all(w[k] for k in w))

    def test_round5_subset(self):
        board_ab.WORDING = 'round5'
        w = board_ab.link2_wording('ab-z', 'suite', 'original', subset={'points': [{'id': 'op.matmul/large/fp16-m2048-k2048-n2048'}], 'of': 'ab-int5'})
        self.assertIn('op.matmul/large/fp16-m2048-k2048-n2048', w['hypothesis'])

    def test_round6_text(self):
        board_ab.WORDING = 'round6'
        for suite in ('original', 'xl'):
            for kind in ('identity', 'suite'):
                w = board_ab.link2_wording('ab-q', kind, suite)
                self.assertIn('round-6 software tree', w['hypothesis'])
                self.assertIn('attention', w['hypothesis'])
                self.assertNotIn('same compiled code', w['hypothesis'])
                self.assertEqual(set(w), {'hypothesis', 'competing_explanations', 'expected_counter_changes',
                                          'expected_observations'})
                self.assertTrue(all(w[k] for k in w))


if __name__ == '__main__':
    unittest.main()
