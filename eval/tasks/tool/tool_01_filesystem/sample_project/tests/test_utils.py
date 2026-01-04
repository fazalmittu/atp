"""Tests for utility functions."""

import pytest
from src.utils import helper_function


def test_helper_function():
    """Test the helper function."""
    config = {"value": 5}
    result = helper_function(config)
    assert result == 10


def test_helper_function_default():
    """Test helper function with default value."""
    # TODO: Add edge case tests
    config = {}
    result = helper_function(config)
    assert result == 0


def test_helper_function_negative():
    """Test helper function with negative value."""
    config = {"value": -3}
    result = helper_function(config)
    assert result == -6

