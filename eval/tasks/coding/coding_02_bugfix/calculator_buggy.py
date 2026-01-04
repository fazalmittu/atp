"""Calculator module with bugs to fix."""


def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


def subtract(a: float, b: float) -> float:
    """Subtract b from a. BUG: returns wrong result."""
    return a + b  # Bug: should be a - b


def multiply(a: float, b: float) -> float:
    """Multiply two numbers. BUG: returns wrong result."""
    return a + b  # Bug: should be a * b


def divide(a: float, b: float) -> float:
    """Divide a by b. BUG: doesn't handle division by zero."""
    return a / b  # Bug: no zero check

