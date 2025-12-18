"""
manual_training
~~~~~~~~~~~~~~~

This script explores how neural netword training works.

The script is a toy example being trained to predict whether
the product of three numbers is positive or negative.
"""
import random
from argparse import ArgumentParser
from collections.abc import Iterator
from pprint import pprint

import pjigrad as pg


def backward_pass(mlp: pg.MLP, loss:pg.Value) -> None:
    """Perform a backward pass on the data.

    :param mlp: The neural network as a :class:`pjigrad.MLP`.
    :param loss: The loss as a :class:`pjigrad.Value`.
    :returns: A :class:`NoneType` object.
    :rtype: None
    """
    # Be sure to zero the gradients to avoid cross contamination
    # of training runs.
    mlp.zero_grad()

    # Perform the backward pass.
    loss.backward()


def build_network(
    inputs: int = 3,
    outputs_by_layer: Iterator[int] = (3, 4, 4, 1),
    seed: int | None = None
) -> pg.MLP:
    """Build the initial neural network.

    :param inputs: (Optional.) The number of inputs to the
        neural network as a :class:`int`. Defaults to `3`.
    :param outputs_by_layer: (Optional.) The number of outputs
        of each layer of the neural network as an iterator of
        :class:`int` objects. This also sets the number of
        layers in the network. Defaults to `(3, 4, 4, 1)`.
    :param seed: (Optional.) A :class:`int` used to seed the
        random number generator to make the parameter values
        in the neural network predictable. Defaults to not
        seeding the generator.
    :returns: A :class:`pjigrad.MLP` object.
    :rtype: pjigrad.MLP
    """
    # If given a seed, seed the random number generator. This
    # is mainly here for testing.
    if seed is not None:
        random.seed(seed)

    # Create and return the MLP.
    return pg.MLP.from_io(inputs, outputs_by_layer)


def create_data(cases: int) -> tuple[tuple[Floats, ...], Floats]:
    """Create the training and validation data sets for the model.

    :param cases: The number of use cases to generate as a
        :class:`int` object.
    :returns: A :class:`tuple` object.
    :rtype: tuple
    """
    # The training data that will become the inputs for each
    # training round.
    trains: list[float] = []

    # The validation data to used to compare to the output of
    # each training round to calculate the loss.
    valids: list[float] = []

    # Generate the training and validation data.
    for _ in range(cases):
        train = tuple(random.randrange(-9, 10) for _ in range(3))
        valid = 1.0
        if len(tuple(n for n in train if n < 0.0)) % 2:
            valid = -1.0
        trains.append(tuple(float(n) for n in train))
        valids.append(valid)

    # Return the training and validation data as tuples.
    return tuple(trains), tuple(valids)


def forward_pass(
    mlp: pg.MLP,
    train: tuple[pg.Floats, ...],
    valid: pg.Floats
) -> bg.Value:
    """Perform a forward pass on the neural network.

    :param mlp: The neural network as a :class:`pjigrad.MLP`
        object.
    :param train: The training data as a :class:`tuple` of
        :class:`tuple` objects of :class:`float` objects.
    :param valid: The validation data as a :class:`tuple` of
        :class:`float` objects.
    :returns: A :class:`pjigrad.Value` object.
    :rtype: pjigrad.Value
    """
    # Perform the forward pass.
    preds = [mlp(t) for t in train]

    # Calculate and return the loss.
    loss = pg.calc.mean_square_error(valid, preds)
    return loss


def update_pass(mlp: pg.MLP, train_rate: float, ds: int = 3) -> None:
    """Update the parameters based on the gradient.

    :param mlp: The neural network as a :class:`pjigrad.MLP`
        object.
    :param train_rate: The training rate for the training
        as a :class:`float` object.
    :param ds: (Optional.) The number of decimal places in
        the displayed values as an :class:`int`.
    :returns: A :class:`NoneType` object.
    :rtype: None
    """
    # This can be done with the parameters more efficiently,
    # but I want to see how it's updated across the MLP.
    for i, layer in enumerate(mlp.layers):
        print(f'Layer {i}')
        for j, n in enumerate(layer.neurons):
            print(f'Neuron {j}')

            # Display the change for each of the neuron's weights.
            for k, w in enumerate(n.w):
                before = round(w.data, ds)
                w.data += train_rate * w.grad
                grad = round(w.grad, ds)
                after = round(w.data, ds)
                print(
                    f'Weight {k}: '
                    f'{before:> .{ds}f} -> '
                    f'{grad:> .{ds}f} -> '
                    f'{after:> .{ds}f}'
                )

            # Display the change for the neuron's bias.
            before = round(n.b.data, ds)
            n.b.data += train_rate * n.b.grad
            grad = round(n.b.grad, ds)
            after = round(n.b.data, ds)
            print(
                f'Bias:     '
                f'{before:> .{ds}f} -> '
                f'{grad:> .{ds}f} -> '
                f'{after:> .{ds}f}'
            )

            print()


def main() -> None:
    """Script mainline."""
    # Parse the command line arguments.
    p = ArgumentParser(description=(
        'See how the gradients are changed by '
        'the training of a neural network.'
    ))
    p.add_argument(
        '-d', '--decimals',
        help='The number of decimal places in the output.',
        default=3,
        type=int
    )
    args = p.parse_args()

    # Create the training and validation data.
    cases = 4
    trains, valids = create_data(cases)

    # Display the training and validation data.
    print('TRAINING DATA')
    pprint(trains)
    print()
    print('VALIDATION DATA')
    pprint(valids)
    print()

    # Build the neural network.
    mlp = build_network(3, [3, 4, 4, 1,])
    print(f'param in mlp: {len(mlp.parameters())}')

    # Perform the forward pass on the neural network and
    # display the loss.
    loss = forward_pass(mlp, trains, valids)
    print(f'loss: {loss.data}')
    print()

    # Perform the backward pass on the neural network.
    backward_pass(mlp, loss)

    # Train the neural network and show the parameters in the
    # loss is more than just the parameters of the neural network.
    update_pass(mlp, 0.1, ds=args.decimals)
    print(f'param in loss: {len(loss._topology)}')


main()
