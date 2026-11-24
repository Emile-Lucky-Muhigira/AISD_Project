import unittest
from src.validation_readiness import validate_chronology, required_children


class ValidationReadinessTests(unittest.TestCase):
    def test_expanding_window_cannot_use_wave3_labels_to_predict_wave2(self):
        validate_chronology(2,2)
        validate_chronology(3,3)
        with self.assertRaises(ValueError):
            validate_chronology(3,2)

    def test_event_yield_accounts_for_unresolved_followup(self):
        self.assertEqual(required_children(150,.1),1500)
        self.assertEqual(required_children(150,.1,.8),1875)
        with self.assertRaises(ValueError):
            required_children(150,.1,0)
