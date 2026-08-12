import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.benchmarks import (
    ew_weights, mcw_weights, mle_covariance, qis_covariance,
    ao_covariance, compute_benchmark_weights, gmv_long_only_qp
)


class TestBasicBenchmarks:
    def test_ew_weights_sum_to_one(self):
        w = ew_weights(100)
        assert abs(w.sum() - 1.0) < 1e-10

    def test_ew_shape(self):
        w = ew_weights(100)
        assert w.shape == (100,)

    def test_ew_equal_weights(self):
        w = ew_weights(10)
        assert np.allclose(w, 0.1)

    def test_mcw_weights_sum_to_one(self):
        mc = np.array([1e9, 2e9, 3e9, 4e9])
        w = mcw_weights(mc)
        assert abs(w.sum() - 1.0) < 1e-10

    def test_mcw_proportional(self):
        mc = np.array([1.0, 2.0, 3.0])
        w = mcw_weights(mc)
        assert np.allclose(w, mc / mc.sum())


class TestCovarianceEstimators:
    def setup_method(self):
        np.random.seed(42)
        self.R = np.random.randn(500, 20) * 0.01  # 500 days, 20 assets

    def test_mle_symmetric(self):
        C = mle_covariance(self.R)
        assert np.allclose(C, C.T)

    def test_mle_shape(self):
        C = mle_covariance(self.R)
        assert C.shape == (20, 20)

    def test_qis_symmetric(self):
        C = qis_covariance(self.R)
        assert np.allclose(C, C.T)

    def test_ao_symmetric(self):
        C = ao_covariance(self.R)
        assert np.allclose(C, C.T, atol=1e-10)

    def test_ao_shape(self):
        C = ao_covariance(self.R)
        assert C.shape == (20, 20)


class TestGMVQP:
    def test_weights_sum_to_one(self):
        n = 10
        np.random.seed(0)
        A = np.random.randn(n, n)
        Sigma = A.T @ A + np.eye(n) * 0.01
        w = gmv_long_only_qp(Sigma)
        assert abs(w.sum() - 1.0) < 1e-5

    def test_weights_nonnegative(self):
        n = 10
        np.random.seed(0)
        A = np.random.randn(n, n)
        Sigma = A.T @ A + np.eye(n) * 0.01
        w = gmv_long_only_qp(Sigma)
        assert (w >= -1e-6).all()

    def test_single_asset(self):
        Sigma = np.array([[0.01]])
        w = gmv_long_only_qp(Sigma)
        assert abs(w[0] - 1.0) < 1e-5


class TestBenchmarkDispatcher:
    def setup_method(self):
        np.random.seed(42)
        self.R = np.random.randn(300, 15) * 0.01

    def test_ew_dispatcher(self):
        w = compute_benchmark_weights('ew', self.R)
        assert abs(w.sum() - 1.0) < 1e-6

    def test_erb_dispatcher(self):
        w = compute_benchmark_weights('erb', self.R)
        assert abs(w.sum() - 1.0) < 1e-6
        assert (w >= 0).all()

    def test_hrp_dispatcher(self):
        w = compute_benchmark_weights('hrp', self.R)
        assert abs(w.sum() - 1.0) < 1e-6

    def test_mle_gmv_dispatcher(self):
        w = compute_benchmark_weights('mle_gmv', self.R)
        assert abs(w.sum() - 1.0) < 1e-6
