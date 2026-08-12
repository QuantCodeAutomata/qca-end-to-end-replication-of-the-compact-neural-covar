import pytest
import numpy as np
import pandas as pd
import torch
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.neural_model import (
    CompactNeuralCovEstimator, LagTransformLayer, SpectrumCleanerBiGRU,
    SharedInverseVolMLP, verify_param_count, get_neural_cov,
    check_symmetry, check_weights_sum_to_one, check_positive_values
)


class TestParameterCount:
    def test_exact_param_count(self):
        model = CompactNeuralCovEstimator()
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params == 2175, f'Expected 2175 parameters, got {n_params}'

    def test_lag_transform_params(self):
        layer = LagTransformLayer()
        n = sum(p.numel() for p in layer.parameters())
        assert n == 5, f'Expected 5 parameters in LagTransformLayer, got {n}'

    def test_bigru_params(self):
        cleaner = SpectrumCleanerBiGRU()
        n = sum(p.numel() for p in cleaner.parameters())
        assert n == 2112 + 33, f'Expected 2145 parameters in BiGRU+head, got {n}'

    def test_mlp_params(self):
        mlp = SharedInverseVolMLP()
        n = sum(p.numel() for p in mlp.parameters())
        assert n == 25, f'Expected 25 parameters in MLP, got {n}'


class TestLagTransform:
    def test_shape(self):
        layer = LagTransformLayer()
        T, n = 100, 20
        R = torch.randn(T, n)
        R_tilde = layer(R)
        assert R_tilde.shape == (T, n), f'Expected ({T},{n}), got {R_tilde.shape}'

    def test_different_sizes(self):
        layer = LagTransformLayer()
        for T, n in [(50, 10), (250, 100), (1200, 350)]:
            R = torch.randn(T, n)
            out = layer(R)
            assert out.shape == (T, n)

    def test_no_nan_output(self):
        layer = LagTransformLayer()
        R = torch.randn(100, 20)
        out = layer(R)
        assert not torch.isnan(out).any(), 'LagTransform output contains NaN'


class TestSpectrumCleaner:
    def test_output_positive(self):
        """Cleaned inverse eigenvalues must be positive (softplus ensures this)."""
        cleaner = SpectrumCleanerBiGRU()
        n = 20
        delta_t_in = 200
        # API: forward(eigenvalues: Tensor, n: int, delta_t_in: int)
        eigenvalues = torch.sort(torch.abs(torch.randn(n)))[0]
        inv_eigs = cleaner(eigenvalues, n, delta_t_in)
        assert inv_eigs.shape == (n,)
        assert (inv_eigs > 0).all(), 'Inverse eigenvalues must be positive'

    def test_different_sizes(self):
        cleaner = SpectrumCleanerBiGRU()
        for n in [50, 100, 200, 350]:
            delta_t_in = n * 10
            eigs = torch.sort(torch.abs(torch.randn(n)))[0]
            out = cleaner(eigs, n, delta_t_in)
            assert out.shape == (n,)
            assert (out > 0).all()


class TestSharedInverseVolMLP:
    def test_output_positive(self):
        """Inverse volatility must be positive (softplus)."""
        mlp = SharedInverseVolMLP()
        sigma = torch.tensor([[0.01], [0.05], [0.02]], dtype=torch.float32)
        out = mlp(sigma)
        assert (out > 0).all(), 'Inverse vol must be positive'

    def test_shared_weights(self):
        """Same model applied to different assets → same architecture."""
        mlp = SharedInverseVolMLP()
        n_params = sum(p.numel() for p in mlp.parameters())
        assert n_params == 25


class TestCompactNeuralCovEstimator:
    def setup_method(self):
        self.model = CompactNeuralCovEstimator()
        self.model.eval()

    def test_forward_shape(self):
        n, T = 30, 200
        R = torch.randn(T, n)
        with torch.no_grad():
            # forward returns tuple of 6: (Sigma_inv, C_inv, D_inv, eigs, vecs, sigma_inv)
            Sigma_inv, *_ = self.model(R, T)
        assert Sigma_inv.shape == (n, n), f'Expected ({n},{n}), got {Sigma_inv.shape}'

    def test_symmetry(self):
        n, T = 20, 150
        R = torch.randn(T, n)
        with torch.no_grad():
            Sigma_inv, *_ = self.model(R, T)
        arr = Sigma_inv.detach().numpy()
        assert np.allclose(arr, arr.T, atol=1e-5), 'Sigma_inv must be symmetric'

    def test_analytic_weights_sum_to_one(self):
        n, T = 25, 200
        R = torch.randn(T, n)
        with torch.no_grad():
            Sigma_inv, *_ = self.model(R, T)
        ones = torch.ones(n)
        denom = ones @ Sigma_inv @ ones
        w = Sigma_inv @ ones / denom
        assert abs(w.sum().item() - 1.0) < 1e-5, 'Analytic GMV weights must sum to 1'

    def test_get_neural_cov_shape(self):
        """get_neural_cov accepts numpy arrays and returns (n,n) covariance."""
        n, T = 20, 150
        R = np.random.randn(T, n).astype(np.float32)
        Sigma = get_neural_cov(self.model, R, n, T)
        assert Sigma.shape == (n, n)
        assert np.allclose(Sigma, Sigma.T, atol=1e-5)

    def test_verify_param_count(self):
        """verify_param_count should not raise for a freshly instantiated model."""
        verify_param_count(self.model)  # raises AssertionError if wrong


class TestFidelityChecks:
    def test_check_symmetry_true(self):
        M = np.eye(5)
        assert check_symmetry(M)

    def test_check_symmetry_false(self):
        M = np.array([[1, 2], [3, 4]])
        assert not check_symmetry(M)

    def test_check_weights_sum_to_one(self):
        w = np.array([0.3, 0.3, 0.4])
        assert check_weights_sum_to_one(w)

    def test_check_positive_values(self):
        assert check_positive_values(np.array([1.0, 2.0, 0.01]))
        assert not check_positive_values(np.array([1.0, -0.1, 0.01]))
