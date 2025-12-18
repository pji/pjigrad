"""
test_neuron
~~~~~~~~~~~

Unit tests for :mod:`pjigrad.neuron`
"""
import json
import random

import pytest as pt

from pjigrad import neuron as nrn
from pjigrad import value as val


# Fixtures.
@pt.fixture
def layer():
    """A Layer for testing."""
    return nrn.Layer([
        nrn.Neuron(
            w=[val.Value(1.0), val.Value(2.0),],
            b=val.Value(3.0)
        ),
        nrn.Neuron(
            w=[val.Value(4.0), val.Value(5.0),],
            b=val.Value(6.0)
        ),
    ])


@pt.fixture
def mlp():
    """An MLP for testing."""
    layers = [
        nrn.Layer([
            nrn.Neuron(
                w=[val.Value(1.0), val.Value(2.0),],
                b=val.Value(3.0)
            ),
            nrn.Neuron(
                w=[val.Value(4.0), val.Value(5.0),],
                b=val.Value(6.0)
            ),
        ]),
        nrn.Layer([
            nrn.Neuron(
                w=[val.Value(6.0), val.Value(5.0),],
                b=val.Value(4.0)
            ),
            nrn.Neuron(
                w=[val.Value(3.0), val.Value(2.0),],
                b=val.Value(1.0)
            ),
        ]),
    ]
    return nrn.MLP(layers)


@pt.fixture
def n():
    """A Neuron for testing."""
    return nrn.Neuron(
        w=[val.Value(1.0), val.Value(2.0),],
        b=val.Value(3.0)
    )


@pt.fixture
def seed():
    """Seed the random number generator for repeatability."""
    random.seed(1138)


class TestNeuron:
    def test__init(self):
        """When initialized with wweights and a bias, pjigrad.neuron.Neuron
        should return a Neuron object with the correct attributes.
        """
        w = (val.Value(1.0), val.Value(2.0))
        b = val.Value(3.0)
        n = nrn.Neuron(w, b)
        assert n.w is w
        assert n.b is b

    def test_astuple(self, n):
        """When called, pjigrad.neuron.Neuron should return the
        weights and bias of the Neuron as a tuple for serialization.
        """
        assert n.astuple() == (
            ((1.0, '', 0.0), (2.0, '', 0.0),),
            (3.0, '', 0.0),
        )

    def test_call(self):
        """When the object is called, pjigrad.neuron.Neuron should
        perform a forward pass on the object.
        """
        w = (val.Value(0.1), val.Value(0.2))
        b = val.Value(0.3)
        n = nrn.Neuron(w, b)
        x = n([0.4, 0.5,])
        assert round(x.data, 4) == 0.4136

    def test_equal(self, n):
        """When compared, two pjigrad.Neuron objects with the same
        weights and bias should be equal.
        """
        equal = nrn.Neuron(
            w=[val.Value(1.0), val.Value(2.0),],
            b=val.Value(3.0)
        )
        unequal = nrn.Neuron(
            w=[val.Value(1.1), val.Value(2.0),],
            b=val.Value(3.0)
        )
        assert equal == n
        assert not unequal == n

    def test_from_num_inputs(self, seed):
        """When given a number of inputs,
        pjigrad.neuron.Neuron.from_num_inputs()
        should return a new Neuron object with the
        correct number of weights for the inputs and
        random values for those weights and the bias.
        """
        n = nrn.Neuron.from_num_inputs(3)
        assert len(n.w) == 3
        assert [round(x.data, 2) for x in n.w] == [-0.42, 0.09, -0.40]
        assert round(n.b.data, 4) == -0.7469

    def test_from_tuple(self):
        """When given a serialized Neuron object,
        pjigrad.neuron.Neuron.from_tuple should
        return the deserialized Neuron object.
        """
        v = nrn.Neuron.from_tuple((
            ((1.0, '', 0.0), (2.0, '', 0.0),),
            (3.0, '', 0.0),
        ))
        assert v.w == (val.Value(1.0), val.Value(2.0))
        assert v.b == val.Value(3.0)

    def test_parameters(self, n):
        """When called, pjigrad.neuron.Nueron.parameter() should
        return a list of the object's parameters: each weight and
        the bias.
        """
        params = n.parameters()
        assert params[0].data == 1.0
        assert params[1].data == 2.0
        assert params[2].data == 3.0

    def test_zero_grad(self):
        """When called, pjigrad.neuron.Neuron.zero_grad() should
        set the grad of each parameter to 0.0.
        """
        w = (val.Value(0.1, grad=0.3), val.Value(0.2, grad=0.4))
        b = val.Value(0.3, grad=0.5)
        n = nrn.Neuron(w, b)
        n.zero_grad()
        assert w[0].grad == 0.0
        assert w[1].grad == 0.0
        assert b.grad == 0.0


class TestLayer:
    def test__init(self):
        """When given an iterator of Neuron objects, pjigrad.neuron.Layer
        should initialize a new Layer object with the neurons.
        """
        neurons = (
            nrn.Neuron(
                w=(val.Value(1.0), val.Value(2.0),),
                b=val.Value(3.0)
            ),
            nrn.Neuron(
                w=(val.Value(4.0), val.Value(5.0),),
                b=val.Value(6.0)
            ),
        )
        layer = nrn.Layer(neurons)
        assert layer.neurons is neurons

    def test_astuple(self, layer):
        """When called, pjigrad.neuron.Layer.astuple() should
        return the serialized Layer object as a tuple.
        """
        assert layer.astuple() == (
            (((1.0, '', 0.0), (2.0, '', 0.0),), (3.0, '', 0.0),),
            (((4.0, '', 0.0), (5.0, '', 0.0),), (6.0, '', 0.0),),
        )

    def test_call(self):
        """When called with inputs as an iterator of floats,
        pjigrad.neuron.Layer should run a forward pass on
        the Layer.
        """
        neurons = (
            nrn.Neuron(
                w=(val.Value(0.1), val.Value(0.2),),
                b=val.Value(0.3)
            ),
            nrn.Neuron(
                w=(val.Value(0.4), val.Value(0.5),),
                b=val.Value(0.6)
            ),
        )
        layer = nrn.Layer(neurons)
        x = [0.15, 0.25, 0.35, 0.45,]
        assert [round(n.data, 4) for n in layer(x)] == [0.3496, 0.6556,]

    def test_equal(self, layer):
        """When compared, two pjigrad.Layer objects with equal
        Neurons should be equal.
        """
        equal = nrn.Layer([
            nrn.Neuron(
                w=[val.Value(1.0), val.Value(2.0),],
                b=val.Value(3.0)
            ),
            nrn.Neuron(
                w=[val.Value(4.0), val.Value(5.0),],
                b=val.Value(6.0)
            ),
        ])
        unequal = nrn.Layer([])
        assert equal == layer
        assert not unequal == layer

    def test_from_io(self, seed):
        """When given a number of inputs and number of outputs,
        pjigrad.neuron.Layer.from_io() should return a new Layer
        object based on the numbers of inputs and outputs.
        """
        layer = nrn.Layer.from_io(3, 2)
        assert len(layer.neurons) == 2
        assert len(layer.neurons[0].w) == 3
        assert len(layer.neurons[1].w) == 3

    def test_parameters(self, layer):
        """When called, pjigrad.neuron.Layer.parameters()
        should return a list of the object's parameters.
        """
        assert [
            v.data for v in layer.parameters()
        ] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0,]


class TestMLP:
    def test__init(self):
        """When given an iterator of Layers, pjigrad.neuron.MLP
        should return an initialized MLP object.
        """
        layers = (
            nrn.Layer([
                nrn.Neuron(
                    w=[val.Value(1.0), val.Value(2.0),],
                    b=val.Value(3.0)
                ),
                nrn.Neuron(
                    w=[val.Value(4.0), val.Value(5.0),],
                    b=val.Value(6.0)
                ),
            ]),
            nrn.Layer([
                nrn.Neuron(
                    w=[val.Value(6.0), val.Value(5.0),],
                    b=val.Value(4.0)
                ),
                nrn.Neuron(
                    w=[val.Value(3.0), val.Value(2.0),],
                    b=val.Value(1.0)
                ),
            ]),
        )
        mlp = nrn.MLP(layers)
        assert mlp.layers is layers

    def test_astuple(self):
        """When called, pjigrad.neuron.MLP.astuple() should
        return the serialized MLP object as a tuple.
        """
        layers = (
            nrn.Layer((
                nrn.Neuron(
                    w=(val.Value(1.0), val.Value(2.0),),
                    b=val.Value(3.0)
                ),
                nrn.Neuron(
                    w=(val.Value(4.0), val.Value(5.0),),
                    b=val.Value(6.0)
                ),
            )),
            nrn.Layer((
                nrn.Neuron(
                    w=(val.Value(6.0), val.Value(5.0),),
                    b=val.Value(4.0)
                ),
                nrn.Neuron(
                    w=(val.Value(3.0), val.Value(2.0),),
                    b=val.Value(1.0)
                ),
            )),
        )
        mlp = nrn.MLP(layers)
        assert mlp.astuple() == (
            (
                (((1.0, '', 0.0), (2.0, '', 0.0),), (3.0, '', 0.0),),
                (((4.0, '', 0.0), (5.0, '', 0.0),), (6.0, '', 0.0),),
            ),
            (
                (((6.0, '', 0.0), (5.0, '', 0.0),), (4.0, '', 0.0),),
                (((3.0, '', 0.0), (2.0, '', 0.0),), (1.0, '', 0.0),),
            ),
        )

    def test_call(self):
        """When given an iterator of floats, pjigrad.neuron.MLP
        should perform a forward pass with the iterator and
        return the result as a list of Values.
        """
        layers = [
            nrn.Layer([
                nrn.Neuron(
                    w=[val.Value(0.1), val.Value(0.2),],
                    b=val.Value(0.3)
                ),
                nrn.Neuron(
                    w=[val.Value(0.4), val.Value(0.5),],
                    b=val.Value(0.6)
                ),
            ]),
            nrn.Layer([
                nrn.Neuron(
                    w=[val.Value(0.6), val.Value(0.5),],
                    b=val.Value(0.4)
                ),
                nrn.Neuron(
                    w=[val.Value(0.3), val.Value(0.2),],
                    b=val.Value(0.1)
                ),
            ]),
        ]
        mlp = nrn.MLP(layers)
        x = [0.15, 0.25, 0.35, 0.45,]
        assert [round(n.data, 4) for n in mlp(x)] == [0.7341, 0.3239,]

    def test_equal(self, mlp):
        """When compared, two pjigrad.MLP objects with equal
        Layers should be equal.
        """
        equal = nrn.MLP([
            nrn.Layer([
                nrn.Neuron(
                    w=[val.Value(1.0), val.Value(2.0),],
                    b=val.Value(3.0)
                ),
                nrn.Neuron(
                    w=[val.Value(4.0), val.Value(5.0),],
                    b=val.Value(6.0)
                ),
            ]),
            nrn.Layer([
                nrn.Neuron(
                    w=[val.Value(6.0), val.Value(5.0),],
                    b=val.Value(4.0)
                ),
                nrn.Neuron(
                    w=[val.Value(3.0), val.Value(2.0),],
                    b=val.Value(1.0)
                ),
            ]),
        ])
        assert equal == mlp

    def test_from_io(self, seed):
        """When given the number of inputs and the number of
        outputs for each layer, pjigrad.neuron.MLP.from_io()
        should return an instance of the class with the
        expected number of input and outputs initialized with
        random weights and biases.
        """
        mlp = nrn.MLP.from_io(3, [4, 4, 1])
        assert isinstance(mlp, nrn.MLP)
        assert len(mlp.layers) == 3
        assert round(mlp.layers[0].neurons[0].w[0].data, 3) == -0.423

    def test_load(self, mlp):
        """Given the path to a serialized MLP object,
        pjigrad.neuron.MLP.load() should return the
        deserialized MLP object.
        """
        path = 'tests/data/_test_neuron__TestMLP__test_load.json'
        result = nrn.MLP.load(path)
        assert result.layers == mlp.layers

    def test_parameters(self, mlp):
        """When called, pjigrad.neuron.MLP.parameters()
        should return a list of the object's parameters.
        """
        assert [v.data for v in mlp.parameters()] == [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
            6.0, 5.0, 4.0, 3.0, 2.0, 1.0,
        ]

    def test_save(self, tmpdir, mlp):
        """Given a file path, pjigrad.neuron.MLP should serialize
        its parameters as a JSON file.
        """
        path = tmpdir / '_test_neuron__TestMLP__test_save.json'
        mlp.save(path)
        assert path.read_text('utf_8') == json.dumps(mlp.astuple())

    def test_save_overwrite(self, tmpdir, mlp):
        """Given a file path and a bool, pjigrad.neuron.MLP should
        serialize its parameters as a JSON file. If the file exists
        and the overwrite bool is False, it should raise an error.
        If the file exists and the overwrite bool is True, it
        should overwrite the file.
        """
        path = tmpdir / '_test_neuron__TestMLP__test_save_overwrite.json'
        path.write_text('spam', 'utf_8')
        with pt.raises(nrn.FileNotSavedError):
            mlp.save(path, False)
        mlp.save(path, True)
        assert path.read_text('utf_8') == json.dumps(mlp.astuple())
