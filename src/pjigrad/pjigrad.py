"""
pjigrad
~~~~~~~

Tools for making and using neural networks.
"""
from collections.abc import Sequence

from pjigrad import calc
from pjigrad.neuron import MLP
from pjigrad.value import Floats, Value, Values


# The training process.
def train(
    mlp: MLP,
    train_data: Sequence[Floats],
    valid_data: Floats,
    train_rate: float,
    iterations: int
) -> MLP:
    """Train a neural network to output the expected result
    when given the input.

    :param mlp: The MLP object being trained.
    :param train_data: The inputs for each round of the training.
    :param valid_data: The validation data to compare training
        outputs against to determine loss.
    :param train_rate: The training rate used to in the
        calculation to determine how much the weights and
        biases will be changed with each training iteration.
    :param iterations: The number of training iterations.
    :returns: A :class:`pjigrad.pjigrad.MLP` object.
    :rtype: pjigrad.pjigrad.MLP
    """
    # Ensure there is validation data for each set of training
    # data.
    if len(train_data) != len(valid_data):
        raise ValueError(
            'There must be one and only one set of training '
            'data for each validation datum.'
        )

    # Perform each training iteration.
    for i in range(iterations):
        mlp, loss = forward_pass(mlp, train_data, valid_data)
        loss = backward_pass(mlp, loss)
        print(f'loss after {i:>2}: {loss.data: }')
        mlp = update_pass(mlp, train_rate)

    # Return the trained MLP.
    return mlp


# Training steps.
def backward_pass(mlp: MLP, loss: Value) -> Value:
    """Perform a backward pass on the loss.

    The :def:`loss` of a model is a measure of how accurate
    the predictions of the model are. It is usually generated
    by comparing the output of the model to the actual data
    from the thing being modeled. In :mod:`pjigrad` the loss
    is calculated in a :class:`pjigrad.Value` object, which
    means it contains the weights and biases used to generate.
    Those parameters are needed to perform the backward pass.

    A :def:`backward pass` on a neural network calculates the
    derivative, or "gradient," of each parameter in the model
    with respect to the final output of the model. This gradient
    is then used to determine how to change the value of those
    parameters in training. Since the gradient calculation
    starts with the output of the network and flows backward
    through the parameters to the first layer of neurons, it is
    called :def:`back propagation` or just the backward pass.

    :param mlp: The MLP object being trained.
    :param loss: The loss Value object from the last
        forward pass.
    :returns: A :class:`pjigrad.value.Value` object.
    :rtype: pjigrad.value.Value
    """
    # Make sure to flush the gradients before running the
    # backward pass to prevent the gradients from old
    # training passes from affecting the current pass.
    mlp.zero_grad()

    # Run the backward pass and return the loss.
    loss.backward()
    return loss


def forward_pass(
    mlp: MLP,
    train_data: Sequence[Floats],
    valid_data: Floats,
    loss_fn: calc.LossFunc = calc.sum_square_error
) -> tuple[MLP, Value]:
    """Perform a forward pass on an MLP.

    A :def:`forward pass` on a neural network feeds input into
    the first layer of the network. The values from those neurons
    then propagate into the next layer of neurons and so on until
    output is emitted from the final layer. In other words, in
    a forward pass the calculations in the neural network flow
    from the first layer to the last to generate the output of
    the network. If the network is being used as a model, this is
    how the model's predictions are generated.

    :param mlp: The MLP object being trained.
    :param train_data: The inputs for each round of the training.
    :param valid_data: The validation data to compare training
        outputs against to determine loss.
    :param loss_fn: (Optional.) A function used to calculate the
        loss of the model. Defaults to :func:`pjigrad.calc.sum_square_error`
    :returns: A :class:`tuple` object containing a
        :class:`pjigrad.neuron.MLP` object and a
        :class:`pjigrad.value.Value`.
    :rtype: tuple
    """
    # Perform a forward pass to get a prediction of from the
    # model.
    predict_ = [mlp(x) for x in train_data]

    # Since MLP can output either a single or multiple Values, we
    # need to turn predict into a sequence of Values.
    predict = []
    for item in predict_:
        if isinstance(item, Value):
            predict.append(item)
        else:
            predict.extend(item)

    # Compare the prediction with the supplied validation data
    # to measure how close the prediction is to the valid data.
    # The measurement is called the "loss."
    loss = loss_fn(valid_data, predict)

    # Return the MLP and the loss measurement.
    return mlp, loss


def update_pass(mlp: MLP, train_rate: float) -> MLP:
    """Update the weights and biases of an MLP based on the
    gradients from training.

    The training process adjusts the models parameters by a
    fraction of that parameter's derivative with respect to
    the final output to better fit the behavior of the
    model's function to the desired output.

    :param mlp: The MLP object being trained.
    :param train_rate: The training rate used to in the
        calculation to determine how much the weights and
        biases will be changed with each training iteration.
    :returns: A :class:`pjigrad.pjigrad.MLP` object.
    :rtype: pjigrad.pjigrad.MLP
    """
    # Train the model to make its output better fit the valid
    # output. Training the model here means updating the value
    # of each of the weights and biases of the model by a small
    # amount of its derivative.
    for p in mlp.parameters():
        p.data += train_rate * p.grad

    # Return the MLP.
    return mlp
