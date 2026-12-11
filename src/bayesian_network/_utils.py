"""Small checks shared by the network (the same style as the checks of the machine-learning-from-scratch project)."""


def check_positive_int(name: str, value: int) -> int:
    """
    Return ``value`` if it is an integer bigger than zero, otherwise raise an error.

    :param name: The name of the variable (for the error message).
    :type name: str

    :param value: The value to check.
    :type value: int

    :raises TypeError: If ``value`` is not an integer.
    :raises ValueError: If ``value`` is not bigger than zero.
    
    :returns: ``value`` if it is a positive integer.
    :rtype: int

    """
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be bigger than zero.")
    return value


def check_seed(value: int) -> int:
    """
    Return ``value`` if it is a non-negative integer, otherwise raise an error.

    :param value: The value to check.
    :type value: int

    :raises TypeError: If ``value`` is not an integer.
    :raises ValueError: If ``value`` is not a non-negative integer.

    :returns: ``value`` if it is a non-negative integer.
    :rtype: int
    """
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("random_state must be an integer.")
    if value < 0:
        raise ValueError("random_state must be a non-negative integer.")
    return value
