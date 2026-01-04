"""Tests for main module."""

import pytest
from src.main import process_data


def test_process_data_basic():
    """Test basic data processing."""
    # TODO: Add more test cases
    input_data = ["Hello", "World"]
    result = process_data(input_data)
    assert result == ["hello", "world"]


def test_process_data_whitespace():
    """Test processing with whitespace."""
    input_data = ["  hello  ", "world  "]
    result = process_data(input_data)
    assert result == ["hello", "world"]


def test_process_data_empty():
    """Test processing empty list."""
    result = process_data([])
    assert result == []

