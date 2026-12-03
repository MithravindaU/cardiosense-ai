import unittest

import pandas as pd

from heart_disease_prediction import build_model, prepare_features


class TestCardioSensePipeline(unittest.TestCase):
    def test_num_target_is_converted_to_binary(self):
        data = pd.DataFrame(
            {
                "age": [45, 52, 61, 39],
                "sex": [1, 0, 1, 0],
                "num": [0, 1, 2, 0],
            }
        )
        X, y = prepare_features(data)
        self.assertEqual(y.tolist(), [0, 1, 1, 0])
        self.assertNotIn("num", X.columns)

    def test_binary_target_is_accepted(self):
        data = pd.DataFrame(
            {"age": [40, 50, 60, 70], "target": [0, 1, 0, 1]}
        )
        X, y = prepare_features(data)
        self.assertEqual(y.tolist(), [0, 1, 0, 1])
        self.assertIn("age", X.columns)

    def test_invalid_multiclass_target_is_rejected(self):
        data = pd.DataFrame(
            {"age": [40, 50, 60], "target": [0, 1, 2]}
        )
        with self.assertRaises(ValueError):
            prepare_features(data)

    def test_missing_target_column_is_rejected(self):
        data = pd.DataFrame({"age": [40, 50, 60]})
        with self.assertRaises(ValueError):
            prepare_features(data)

    def test_pipeline_can_fit_mixed_features(self):
        data = pd.DataFrame(
            {
                "age": [40, 50, None, 70, 45, 55],
                "chest_pain": ["a", "b", "a", "c", None, "b"],
            }
        )
        labels = pd.Series([0, 1, 0, 1, 0, 1])
        model = build_model(data)
        model.fit(data, labels)
        self.assertEqual(len(model.predict(data)), len(data))


if __name__ == "__main__":
    unittest.main()
