import csv
import json
from pathlib import Path
import tempfile
import unittest

from research.select_basket_candidates import selection_reason, select_catalogue


def row(**kwargs):
    return dict(dict(symbol='EURUSD', timeframe='H1', analysis_mode='local_nbar',
                     ev_in_usd=10, ev_validation_usd=10, ev_oos_usd=10, out_obs=150), **kwargs)


class BasketSelectionTests(unittest.TestCase):
    def test_inclusive_count_and_ev_ratio_boundaries(self):
        for test in (5, 10, 20):
            self.assertEqual(selection_reason(row(ev_oos_usd=test)), '')
        for test in (4.99999, 20.00001):
            self.assertTrue(selection_reason(row(ev_oos_usd=test)))
        self.assertTrue(selection_reason(row(out_obs=149)))
        self.assertEqual(selection_reason(row(out_obs='150')), '')

    def test_test_is_compared_to_both_samples_symmetrically(self):
        self.assertTrue(selection_reason(row(ev_validation_usd=21)))
        self.assertTrue(selection_reason(row(ev_validation_usd=4.9)))
        self.assertTrue(selection_reason(row(ev_in_usd=21)))
        self.assertTrue(selection_reason(row(ev_in_usd=4.9)))
        self.assertEqual(selection_reason(row(ev_in_usd=5, ev_oos_usd=10, ev_validation_usd=20)), '')

    def test_zero_missing_nonfinite_and_invalid_counts_rejected(self):
        for key in ('ev_in_usd', 'ev_validation_usd', 'ev_oos_usd'):
            for value in (0, -1, '', None, float('nan'), float('inf')):
                self.assertTrue(selection_reason(row(**{key: value})))
        for count in ('', None, float('nan'), float('inf'), 150.5):
            self.assertTrue(selection_reason(row(out_obs=count)))

    def test_all_matches_retained_without_previous_screen_or_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'source.csv'
            output = Path(tmp)/'selection'
            rows = [row(in_obs=1, validation_obs=1, score_status='fragile', score=0) for _ in range(605)]
            rows.append(dict(rows[0], out_obs=149))
            with source.open('w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter=';')
                writer.writeheader(); writer.writerows(rows)
            summary = select_catalogue(source, output)
            self.assertEqual(summary['counts']['selected'], 605)
            self.assertEqual(len(json.loads((output/'basket.json').read_text(encoding='utf-8'))['candidates']), 605)
            self.assertEqual(summary['counts']['total'], 606)


if __name__ == '__main__':
    unittest.main()
