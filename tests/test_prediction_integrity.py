import unittest
import app as module

class PredictionIntegrityTests(unittest.TestCase):
    def test_depleted_shelf_life_is_zero(self):
        module.history.clear()
        module.alert_log.clear()
        module.current_alert_info = None
        module.latest_data = {"status": "UNKNOWN"}
        module.reading_count = 24 * 30
        response = module.app.test_client().post('/api/data', json={'temp':8,'hum':50})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(module.latest_data['predicted_rsl_days'], 0.0)
        self.assertEqual(module.history[-1]['rsl'], 0.0)
