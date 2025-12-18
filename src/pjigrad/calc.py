"""
calc
~~~~

Simple math calculations for :mod:`pjigrad`.
"""
from collections.abc import Callable, Sequence

from pjigrad.value import Floats, Value, Values


# Types.
LossFunc = Callable[[Values | Floats, Values | Floats], Value]


# Loss functions.
def mean_square_error(
    valid_data: Values | Floats,
    prediction: Values | Floats
) -> Value:
    """Determine the loss of the neural network by calculating
    the average of the squared differences between the validation
    data and the prediction.

    :param valid_data: The validation data as an Sequence of
        :class:`pjigrad.Value` object.
    :param prediction: The predictions of a neural network as
        an Sequence of :class:`float` objects.
    :returns: A :class:`pjigrad.Value` object.
    :rtype: pjigrad.Value
    """
    num_values = min(len(item) for item in [valid_data, prediction])
    return sum_square_error(valid_data, prediction) / num_values


def sum_square_error(
    valid_data: Values | Floats,
    prediction: Values | Floats
) -> Value:
    """Determine the loss of the neural network by calculating
    the sum of the squared differences between the validation
    data and the prediction.

    :param valid_data: The validation data as an Sequence of
        :class:`pjigrad.Value` object.
    :param prediction: The predictions of a neural network as
        an Sequence of :class:`float` objects.
    :returns: A :class:`pjigrad.Value` object.
    :rtype: pjigrad.Value
    """
    # Converting everything to Values to make mypy happy.
    valids = [Value.to_value(v) for v in valid_data]
    preds = [Value.to_value(p) for p in prediction]

    result = sum((v - p) ** 2 for v, p in zip(valids, preds))

    # mypy thinks a Literal[0] can appear here. Must be in stub of sum().
    if not isinstance(result, Value):
        raise TypeError('You should not get anything but Value here.')

    return result
