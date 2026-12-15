#!/usr/bin/env python3

import unittest
import warnings
from unittest import mock

import numpy
import torch

import qpytorch
from qpytorch.test import BaseTestCase


class TestNumpyTorchCheck(BaseTestCase, unittest.TestCase):
    seed = 0

    def _warnings(self, np_version, torch_version):
        with mock.patch.object(numpy, "__version__", np_version), mock.patch.object(
            torch, "__version__", torch_version
        ), warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            qpytorch._check_numpy_torch()
        return [x for x in w if issubclass(x.category, RuntimeWarning)]

    def test_check(self):
        self.assertEqual(len(self._warnings("2.1.0", "2.2.2")), 1)
        self.assertEqual(len(self._warnings("2.1.0", "2.3.0")), 0)
        self.assertEqual(len(self._warnings("1.26.4", "2.2.2")), 0)
        self.assertEqual(len(self._warnings("2.0.0", "2.10.0+cpu")), 0)


if __name__ == "__main__":
    unittest.main()
