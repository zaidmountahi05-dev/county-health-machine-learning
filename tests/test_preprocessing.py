"""Regression checks for the preprocessing leakage fixed in this project."""

import unittest
import numpy as np
from sklearn.model_selection import KFold, cross_validate
from health_analysis import build_models


class PreprocessingTests(unittest.TestCase):
    def test_cross_validation_learns_medians_from_each_training_fold(self):
        # The held-out blocks have deliberately different distributions.
        x = np.array([[1, np.nan], [2, 2], [3, 3], [4, 4],
                      [100, 100], [200, 200], [300, 300], [400, 400]], dtype=float)
        y = np.arange(8, dtype=float)
        splits = list(KFold(n_splits=2).split(x))
        for name, model in build_models().items():
            if name in {"Random Forest", "Gradient Boosting"}:
                model.set_params(model__n_estimators=2)
            with self.subTest(model=name):
                result = cross_validate(model, x, y, cv=splits,
                                        return_estimator=True, error_score="raise")
                for estimator, (train, _) in zip(result["estimator"], splits):
                    np.testing.assert_allclose(
                        estimator.named_steps["imputer"].statistics_,
                        np.nanmedian(x[train], axis=0))

    def test_prediction_does_not_refit_preprocessing(self):
        model = build_models()["Ridge Regression"]
        x = np.array([[1, 2], [2, np.nan], [4, 8], [8, 16]], dtype=float)
        model.fit(x, [1, 2, 4, 8])
        medians = model.named_steps["imputer"].statistics_.copy()
        means = model.named_steps["scaler"].mean_.copy()
        prediction = model.predict([[1e9, np.nan]])
        self.assertTrue(np.isfinite(prediction).all())
        np.testing.assert_array_equal(model.named_steps["imputer"].statistics_, medians)
        np.testing.assert_array_equal(model.named_steps["scaler"].mean_, means)


if __name__ == "__main__":
    unittest.main()
