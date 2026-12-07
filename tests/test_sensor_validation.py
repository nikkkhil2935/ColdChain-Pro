import unittest
import app as module

class SensorTests(unittest.TestCase):
    def setUp(self):
        module.history.clear()
        module.alert_log.clear()
        module.current_alert_info = None
        module.latest_data = {"status": "UNKNOWN"}
        module.reading_count = 0
        self.client = module.app.test_client()

    def test_invalid_payloads_do_not_mutate_history(self):
        for payload in [[], {"temp": True, "hum": 50}, {"temp": float("nan"), "hum": 50}, {"temp": 8, "hum": 101}, {"temp": 8, "hum": 50, "lat": 91}]:
            self.assertEqual(self.client.post('/api/data', json=payload).status_code, 400)
        self.assertEqual(module.history, [])

    def test_elapsed_sample_counter_survives_history_limit(self):
        module.reading_count = module.HISTORY_MAX_LEN
        self.assertEqual(self.client.post('/api/data', json={"temp":8,"hum":50}).status_code, 200)
        self.assertEqual(module.latest_data['journey_time_hours'], module.HISTORY_MAX_LEN * module.SENSOR_INTERVAL_HOURS)
        self.assertEqual(module.reading_count, module.HISTORY_MAX_LEN + 1)

if __name__ == '__main__':
    unittest.main()
