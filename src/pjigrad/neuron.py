"""
neuron
~~~~~~

The implementation of a neural network.
"""
import random
from abc import abstractmethod
from collections.abc import Sequence
from json import dumps, loads
from pathlib import Path
from typing import Any, Self

from pjigrad.value import Floats, Value, Values, ValueTuple


# Typing.
NeuronTuple = tuple[tuple[ValueTuple, ...], ValueTuple]
LayerTuple = tuple[NeuronTuple, ...]
MLPTuple = tuple[LayerTuple, ...]


# Exceptions
class FileNotSavedError(IOError):
    """The file you were trying to save didn't save."""


# Classes.
class Module:
    """A base class for neural network objects."""
    @abstractmethod
    def parameters(self) -> Values:
        """Return the parameters of the module.

        The parameters of the Module are the weights and biases
        of the neurons in the network. These are used to perform
        a backward pass when training the neural network.

        :returns: A :class:`list` object of :class:`pjigrad.Value`
            objects.
        :rtype: list
        """
        raise NotImplementedError('Module subclasses must implement.')

    def zero_grad(self) -> None:
        """Zero out the gradient on every parameter.

        :returns: A :class:`NoneType` object.
        :rtype: None
        """
        for param in self.parameters():
            param.grad = 0.0


class Neuron(Module):
    """A neuron in a neural network.

    :param w: The weights for the Neuron as an Sequence of
        :class:`pjigrad.Value` objects. There must be
        the same number of weights as there are expected
        inputs. In the forward pass each input is multiplied
        by a weight.
    :param b: The bias of the Neuron as a :class:`pjigrad.Value`
        object.
    :returns: A :class:`pjigrad.neuron.Neuron` object.
    :rtype: pjigrad.neuron.Neuron
    """
    @classmethod
    def from_num_inputs(cls, num_inputs: int) -> Self:
        """Create a new object based on the number of inputs.
        The Neuron object created will have that number of
        weights. The value of the weights and the bias will
        be randomized.

        :param num_inputs: The number of inputs expected by
            the neuron.
        :returns: A :class:`pjigrad.neuron.Neuron` object.
        :rtype: pjigrad.neuron.Neuron
        """
        return cls(
            w=[Value(random.uniform(-1, 1)) for _ in range(num_inputs)],
            b=Value(random.uniform(-1, 1))
        )

    @classmethod
    def from_tuple(cls, o: NeuronTuple) -> Self:
        """Deserialize a Neuron object from a tuple.

        :param o: The serialized Neuron object.
        :returns: The deserialized :class:`pjigrad.neuron.Neuron`
            object.
        :rtype: pjigrad.neuron.Neuron
        """
        w, b = o
        return cls(
            w=tuple(Value(*v) for v in w),
            b=Value(*b)
        )

    def __init__(self, w: Values, b: Value) -> None:
        # The weights of the Neuron.
        self.w = tuple(w)

        # The bias of the Neuron.
        self.b = b

    def __call__(self, x: Floats | Values) -> Value:
        """Forward pass for the neuron.

        The Neuron takes the inputs, multiplies each input by
        a weight, sums all those products, adds the bias to
        the sum, and then does a tanh on the result.

        :param x: The inputs to the Neuron. This should be
            an Sequence of the same length as the weights
            for the Neuron.
        :returns: A :class:`pjigrad.Value` object.
        :rtype: pjigrad.Value
        """
        # Multiple each input value with a weight value. Then
        # sum those products with the bias.
        x_ = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)

        # Run the tanh function on the result to get the value
        # into the -1 < x < 1 range.
        out = x_.tanh()

        return out

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, self.__class__):
            return NotImplemented
        return self.w == other.w and self.b == other.b

    def __repr__(self) -> str:
        cls = self.__class__.__name__
        return f'{cls}(w={self.w!r}, b={self.b!r})'

    def astuple(self) -> NeuronTuple:
        """Create a tuple of the weights and bias of the Neuron
        for serialization.

        :returns: A :class:`tuple` of the serialized weights and
            the serialized bias.
        :rtype: tuple
        """
        return (
            tuple(v.astuple() for v in self.w),
            self.b.astuple()
        )

    def parameters(self) -> Values:
        """Return the parameters of the neuron.

        The parameters of the Neuron are the weights and the bias.
        These are used to perform a backward pass when training
        the neural network.

        :returns: A :class:`list` object of :class:`pjigrad.Value`
            objects.
        :rtype: list
        """
        return [*self.w, self.b]


class Layer(Module):
    """A layer of neurons in a neural network.

    :param neurons: An Sequence of :mod:`pjigrad.neuron.Neuron`
        objects.
    :returns: A :class:`pjigrad.neuron.Layer` objects.
    :rtype: pjigrad.neuron.Layer
    """
    @classmethod
    def from_io(cls, num_inputs: int, num_outputs: int) -> Self:
        """Create a neuron layer based on the number of inputs
        and outputs it should have.

        :param num_inputs: The number of inputs for each Neuron
            in the Layer.
        :param num_outputs: The number of Neurons in the Layer.
        :returns: A :class:`pjigrad.neuron.Layer` object.
        :rtype: pjigrad.neuron.Layer
        """
        return cls([
            Neuron.from_num_inputs(num_inputs)
            for _ in range(num_outputs)
        ])

    @classmethod
    def from_tuple(cls, data: LayerTuple) -> Self:
        """Deserialize a :class:`pjigrad.Layer` object.

        :param data: A Layer object serialized as JSON.
        :returns: A :class:`pjigrad.Layer` object.
        :rtype: pjigrad.Layer
        """
        neurons = [Neuron.from_tuple(t) for t in data]
        return cls(neurons)

    def __init__(self, neurons: Sequence[Neuron]) -> None:
        self.neurons = tuple(neurons)

    def __call__(self, x: Floats | Values | Value) -> Values | Value:
        """Forward pass for a neuron layer.

        :param x: The inputs to the Layer as an Sequence of
            Value objects.
        :returns: A :class:`list` of :class:`pjigrad.Value`
            objects or a :class:`pjigrad.Value` object.
        :rtype: list | pjigrad.Value
        """
        if isinstance(x, Value):
            x = [x,]
        outs = [n(x) for n in self.neurons]
        return outs if len(outs) != 1 else outs[0]

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, self.__class__):
            return NotImplemented
        return self.neurons == other.neurons

    def __repr__(self) -> str:
        cls = self.__class__.__name__
        return f'{cls}(neurons={self.neurons!r})'

    def astuple(self) -> LayerTuple:
        """Return a serialized Layer object.

        :returns: A :class:`tuple` object that can be used to
            initialize a new Layer object with the serialized
            data from this object.
        :rtype: tuple
        """
        return tuple(n.astuple() for n in self.neurons)

    def parameters(self) -> Values:
        """The parameters of the Layer.

        The parameters of the Layer are the weights and biases
        of the :class:`pjigrad.Neuron` objects in the Layer.
        These are used to perform a backward pass when training
        the neural network.

        :returns: A :class:`list` object of :class:`pjigrad.Value`
            objects.
        :rtype: list
        """
        return [
            p for neuron in self.neurons
            for p in neuron.parameters()
        ]


class MLP(Module):
    """A Multilayer Perceptron.

    A :def:`perceptron` is a algorithm for machine learning via
    binary classifiers. A :def:`binary classifier` is a function
    that determines whether an input belongs in one of two classes.
    This makes this MLP seem misnamed, but it's the term that
    was used in the video.

    For the purposes of :mod:`pjigrad` this class is a neural
    network.

    :param layers: An Sequence of :class:`pjigrad.neuron.Layer`
        objects.
    :returns: An initialized :class:`pjigrad.neuron.MLP` object.
    :rtype: pjigrad.neuron.MLP
    """
    @classmethod
    def from_io(cls, num_inputs: int, num_outputs: Sequence[int]) -> Self:
        """Create an MLP based on the number of inputs
        and outputs it should have. The weights and bias
        of each Neuron are randomly generated.

        :param num_inputs: The number of inputs for each Neuron
            in the first Layer.
        :param num_outputs: An Sequence giving the number of
            Neurons in each Layer.
        :returns: A :class:`pjigrad.neuron.MLP` object.
        :rtype: pjigrad.neuron.MLP
        """
        sz = [num_inputs, *num_outputs]
        return cls([
            Layer.from_io(sz[i], sz[i + 1])
            for i in range(len(num_outputs))
        ])

    @classmethod
    def from_tuple(cls, data: MLPTuple) -> Self:
        """Deserialize a :class:`pjigrad.MLP` object.

        :param data: A serialized MLP object as a :class:`tuple`.
        :returns: A :class:`pjigrad.MLP` object.
        :rtype: pjigrad.MLP
        """
        layers = [Layer.from_tuple(t) for t in data]
        return cls(layers)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Load a serialized :class:`pjigrad.MLP` from file.

        :param path: The path to a file with JSON serialized MLP object.
        :returns: A :class:`pjigrad.MLP` object.
        :rtype: pjigrad.MLP
        """
        path = Path(path)
        text = path.read_text()
        data = loads(text)
        return cls.from_tuple(data)

    def __init__(self, layers: Sequence[Layer]) -> None:
        self.layers = tuple(layers)

    def __call__(self, x: Floats | Values) -> Values | Value:
        """Forward pass for an MLP.

        :param x: The inputs to the MLP as an Sequence of
            Value objects.
        :returns: A :class:`list` of :class:`pjigrad.Value`
            objects or a :class:`pjigrad.Value` object.
        :rtype: list | pjigrad.Value
        """
        # Converting x to Values to keep mypy happy.
        out: Values | Value = [Value.to_value(n) for n in x]

        # Process each layer.
        for layer in self.layers:
            out = layer(out)

        # Return the result.
        return out

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, self.__class__):
            return NotImplemented
        return self.layers == other.layers

    def __repr__(self) -> str:
        cls = self.__class__.__name__
        return f'{cls}(layers={self.layers!r})'

    def astuple(self) -> MLPTuple:
        """Return a serialized MLP object.

        :returns: A :class:`tuple` object that can be used to
            initialize a new MLP object with the serialized
            data from this object.
        :rtype: tuple
        """
        return tuple(layer.astuple() for layer in self.layers)

    def parameters(self) -> Values:
        """The parameters of the MLP.

        The parameters of the MLP are the weights and
        biases of the :class:`pjigrad.Neuron` objects
        in the :class:`pjigrad.Layer` objects of the MLP.
        These are used to perform a backward pass when
        training the neural network.

        :returns: A :class:`list` object of :class:`pjigrad.Value`
            objects.
        :rtype: list
        """
        return [
            p for layer in self.layers
            for p in layer.parameters()
        ]

    def save(self, path: str | Path, overwrite: bool = False) -> None:
        """Serialize the object to a file.

        :param path: A path for saving the MLP object as JSON.
        :param overwrite: (Optional.) Whether to overwrite an
            existing file.
        :returns: A :class:`NoneType` object.
        :rtype: None
        """
        # Covert a string to a Path object for path operations.
        path = Path(path)

        # Only overwrite files when told to.
        if path.exists() and not overwrite:
            raise FileNotSavedError(f'{path} already exists.')

        # Write the JSON for the object's serialization as a file.
        text = dumps(self.astuple())
        path.write_text(text)
