"""
test_pjigrad
~~~~~~~~~~~~

Unit tests for :mod:`pjigrad.pjigrad`.
"""
import random

import pytest as pt

from pjigrad import neuron as nrn
from pjigrad import pjigrad


# Fixtures.
@pt.fixture
def seed():
    """Seed the random number generator for a test."""
    random.seed(1138)


@pt.fixture
def mlp(seed):
    """A pjigrad.neuron.MLP object for testing."""
    return nrn.MLP.from_io(2, [3, 1])


@pt.fixture
def valid():
    """The validation data for testing model loss."""
    return [1.0,]


@pt.fixture
def x():
    """A series of inputs for testing."""
    return [[2.0, 3.0,],]


# Test cases.
def test_backward_pass(mlp, valid, x):
    """Given an MLP object and the loss as a Value object,
    pjigrad.pjigrad.backward_pass() should zero the
    gradients of the MLP's parameters, run the backward
    pass, and return the updated loss Value.
    """
    predict = [mlp(item) for item in x]
    loss = sum(
        (a - e) ** 2
        for e, a in zip(valid, predict)
    )
    for v in loss._prev:
        v.grad = 1.0
    loss = pjigrad.backward_pass(mlp, loss)
    params = mlp.parameters()
    assert round(loss.data, 4) == 2.9115
    assert round(params[0].grad, 4) == 2.3484


def test_forward_pass(mlp, valid, x):
    """Given a MLP object, an iterator of an iterator of floats of
    training data, and an iterator of floats as the expected MLP
    output, :func:`pjigrad.pjigrad.forward_pass` should return
    the MLP and a Value for the loss of the pass.
    """
    act_mlp, loss = pjigrad.forward_pass(mlp, x, valid)
    assert act_mlp is mlp
    assert round(loss.data, 4) == 2.9115


def test_train(mlp, valid, x):
    """Given an MLP, an iterator of iterators of floats with training
    data, an iterator of floats with validation data, a float with
    the training rate, and an int with the number of training iterations,
    pjigrad.pjigrad.train() should perform the training and return the
    MLP object.
    """
    params = mlp.parameters()
    assert round(params[0].data, 4) == -0.4225
    mlp = pjigrad.train(mlp, x, valid, -0.1, 5)
    assert round(params[0].data, 4) == -0.5651


def test_train_too_much_train_data(mlp, valid, x):
    """If there is not a validation datum for each set of training
    data, pjigrad.pjigrad.train() should trow a ValueError exception.
    """
    x = [*x, [4.0, 5.0,]]
    with pt.raises(ValueError):
        pjigrad.train(mlp, x, valid, -0.01, 20)


def test_train_train_data_too_narrow(mlp, valid):
    """
    """
    x = [[2.0,],]
    pjigrad.train(mlp, x, valid, -0.01, 20)


def test_update_pass(mlp):
    """Given an MLP object and a float, pjigrad.pjigrad.update()
    should modify the weights and biases by an amount based on
    their gradients and the training rate.
    """
    params = mlp.parameters()
    for p in params:
        p.grad = 0.5
    assert round(params[0].data, 4) == -0.4225
    mlp = pjigrad.update_pass(mlp, 0.1)
    assert round(params[0].data, 4) == -0.3725
