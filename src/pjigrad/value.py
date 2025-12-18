"""
value
~~~~~

The implementation of :class:`Value`.
"""
import math
from collections.abc import Callable, Sequence
from operator import attrgetter
from typing import Self


# Typing.
Floats = Sequence[float]
Values = Sequence['Value']
ValueTuple = tuple[float, str, float]


# A generic back propagation function to use as a default
# when creating Value objects.
def _backward() -> None:
    pass


# The Value class.
class Value:
    """A datum within a neural network.

    :param data: The value of the data as a float.
    :param label: (Optional.) A name for the Value when
        displayed in visualizations of the neural network.
        Defaults to an empty string.
    :param grad: (Optional.) The gradient of the Value
        in the neural network. This measures how the
        Value contributes to the final result of the
        neural network (it's the derivative of the result).
        Defaults to `0.0`.
    :param _prev: (Optional.) Do not set manually. This is
        the Value objects used to construct this Value. In
        the neural network, these are used to determine the
        gradients for each of the inputs, weights, and baises
        through back propagation. Defaults to an empty set,
        which means the Value is not derived from other Values.
    :param _op: (Optional.) Do not set manually. This is the
        operation used to derive the Value. It's used in
        determining how the Value should be differentiated
        in the neural network. Defaults to an empty string,
        which means the Value was not derived from other
        Values.
    :param _backward: (Optional.) Do not manually set. This
        is the function used to calculate the gradient of
        the value. It's usually a closure set by the
        operation the Value was used in. Defaults to
        :func:`pjigrad.value._backward`.
    :rtype: pjigrad.value.Value
    :returns: A :class:`pjigrad.value.Value` object.
    """
    @classmethod
    def to_value(cls, n: Value | float) -> Value:
        """Make sure the data is a Value."""
        if isinstance(n, (float, int)):
            return cls(n, label=str(n))
        return n

    def __init__(
        self, data: float,
        label: str = '',
        grad: float = 0.0,
        _prev: Sequence[Value] = tuple(),
        _op: str = '',
        _backward: Callable[[], None] = _backward
    ) -> None:
        self.data = data
        self.label = label
        self.grad = grad
        self._op = _op
        self._prev = _prev

        # The back propagation function.
        self._backward = _backward

    # Representations.
    def __hash__(self) -> int:
        return id(self)

    def __repr__(self) -> str:
        name = self.__class__.__name__
        return (
            f'{name}(data={self.data}, '
            f'_prev={self._prev}, '
            f'label={self.label!r}, '
            f'_op={self._op!r})'
        )

    # Equivalence testing.
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, self.__class__):
            return NotImplemented
        return (
            self.data == other.data
            and compare_prev(self._prev, other._prev)
            and self._op == other._op
            and self.label == other.label
            and self.grad == other.grad
        )

    # Operation overrides.
    # The main purpose of overriding these is to update the
    # Value.Backward() method with one that produces the
    # derivative of the operation that was performed. The
    # Value.backward() method is how the gradient of the
    # Value is produced during the backward pass. The
    # gradient is used in training the neural network.
    def __add__(self, other: object) -> Self:
        cls = self.__class__

        # Ensure the other side of the equation is a Value.
        if isinstance(other, (float, int)):
            other = cls(other, label=str(other))
        if not isinstance(other, cls):
            return NotImplemented

        out = cls(
            self.data + other.data,
            _prev=(self, other),
            _op='+'
        )
        out.label = f'{self.label}+{other.label}'

        # ∂x/∂F of F = x + y is 1.0.
        def _backward() -> None:
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: object) -> Self:
        cls = self.__class__

        # Ensure the other side of the equation is a Value.
        if isinstance(other, (float, int)):
            other = cls(other, label=str(other))
        if not isinstance(other, cls):
            return NotImplemented

        out = cls(
            self.data * other.data,
            label=f'{self.label}*{other.label}',
            _prev=(self, other),
            _op='*'
        )

        # ∂x/∂F of F = x * y is y.
        def _backward() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __neg__(self) -> Self:
        return self * -1.0

    def __radd__(self, other: Self | float) -> Self:
        return self + other

    def __rmul__(self, other: Self | float) -> Self:
        return self * other

    def __rsub__(self, other: object) -> Self:
        cls = self.__class__

        # Ensure the other side of the equation is a Value.
        if isinstance(other, (float, int)):
            other = cls(other, label=str(other))

        if isinstance(other, cls):
            return other - self
        else:
            return NotImplemented

    def __pow__(self, other: float) -> Self:
        cls = self.__class__
        if not isinstance(other, (int, float)):
            raise TypeError('Can only ** floats.')
        out = cls(
            self.data ** other,
            label=f'{self.label}**{other}',
            _prev=(self,),
            _op=f'**{other}'
        )

        def _backward():
            self.grad += (other * self.data ** (other - 1)) * out.grad

        out._backward = _backward
        return out

    def __sub__(self, other: object) -> Self:
        if isinstance(other, (self.__class__, float)):
            return self + (-other)
        else:
            return NotImplemented

    def __truediv__(self, other: Self | float) -> Self:
        return self * other ** -1

    # Properties.
    @property
    def _prev(self) -> set[Self]:
        return self.__prev

    @_prev.setter
    def _prev(self, it: Sequence[Self]) -> None:
        self.__prev = set(it)

    # Additional operations.
    def exp(self) -> Self:
        """Perform an exponentiation operation on the object.
        Exponentiation is `e ** x` where e is the constant e
        and x is the value being exponentiated.
        """
        cls = self.__class__
        x = self.data
        out = cls(
            math.exp(x),
            label=f'{self.label}_exp',
            _prev=(self,),
            _op='exp'
        )

        # ∂x/∂F of F = e ** x is e ** x.
        def _backward():
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> Self:
        """Perform the tanh operation on the object."""
        cls = self.__class__
        x = self.data
        t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)
        out = cls(
            t,
            label=f'{self.label}_tanh',
            _prev=(self,),
            _op='tanh'
        )

        # ∂x/∂F of F = tanh(x) is:
        # 1 - ((e ** (2 * x) - 1) / (e ** (2 * x) + 1)) ** 2
        def _backward() -> None:
            self.grad = (1 - t ** 2) * out.grad

        out._backward = _backward
        return out

    # Serialization.
    def astuple(self) -> ValueTuple:
        """Get a tuple of the object for serialization.

        ..warning:
            This will not serialize the private attributes
            Value._prev, Value._op, and Value_backward.
            Those will need to be reconstructed when the
            neural network is reconstructed.
        """
        return (self.data, self.label, self.grad)

    # The backwards pass.
    def backward(self) -> None:
        """Perform back propagation."""
        self._topology: list[Value] = list()
        self._visited: set[Value] = set()

        def topological_sort(v: 'Value') -> None:
            """Perform a topological sort."""
            if v not in self._visited:
                # visited is used to track whether we've seen this Value
                # before.
                #
                # It's not explained in the video why this is done with
                # a separate set rather than just looking for the object
                # in the list topo, but my guess is that the set lookup
                # is enough faster than the list in search that it
                # justifies the inefficient memory usage.
                self._visited.add(v)

                # Recursively search through the children to find all
                # the Values.
                for child in v._prev:
                    topological_sort(child)

                # topo is used to record the Values seen in the order
                # they are seen.
                #
                # The requirement to maintain the correct order is why
                # you can't use the visited set for this.
                self._topology.append(v)

        topological_sort(self)
        self.grad = 1.0
        for node in reversed(self._topology):
            node._backward()


# Value utility functions.
def compare_prev(a: set[Value], b: set[Value]) -> bool:
    """Compare the `_prev` attribute of :class:`pjigrad.value.Value`
    objects.
    """
    attrs = ['data', 'label', 'grad', '_op']
    a_ = sorted(list(a), key=attrgetter(*attrs))
    b_ = sorted(list(b), key=attrgetter(*attrs))
    return a_ == b_
