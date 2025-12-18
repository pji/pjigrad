# pjigrad

A toy implementation of a neural network to use for understanding
how they work. This is based off of the `micrograd` project here:

[micrograd](https://github.com/karpathy/micrograd)

It was created while going through the author's, Andrej Karpathy,
YouTube video on the creation of `micrograd` here:

[building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0)

My notes from that video are in the comments of the various
Python files. The code is adapted from those original sources
to match my own idiosyncrasies/pathologies. The changes are
just me thinking through the code to learn from it, and
shouldn't be taken as ideas to improve it or any claim on
original work. This is just me trying to understand how
neural networks—and the Large Language Models (LLM) that
have grown from them—work.


## Running pjigrad

`pjigrad` can be run with the following command from the root
of the repository, depending on how Python is set up on your
system:

```
python -m pjigrad
```

There are also three example scripts that can be run. The
`explore_derivatives` script shows how the gradients are
calculated for a neuron.

```
python examples/explore_derivatives.py
```

The `manual_training` script shows how training changes the
neurons in a neural network.

```
python examples/manual_training.py
```

The `torch_neuron` script shows how a neuron could be built
with Meta's [PyTorch](https://pytorch.org) library.

```
python examples/torch_neuron.py
```


## Testing pjigrad

The unit tests for `pjigrad` are built with the `pytest` library,
and can be run with the following, depending on the setup of
Python and `pytest` on your system:

```
pytest tests
```
