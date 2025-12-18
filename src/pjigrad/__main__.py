"""
__main__
~~~~~~~~

An arbitrary example of how :mod:`pjigrad` can be used to create and
train a simple network to perform a function. The script sets the
training data for the model and the validation data. It then creates
a Multilayer Perceptron (MLP) object to be the neural network. It
then runs a set number of training passes and shows the results
before and after the training for comparison.
"""
from pjigrad.neuron import MLP
from pjigrad.pjigrad import train


def main():
    """Script mainline."""
    # Train with the following four lists of input.
    training_data = [
        [2.0, 3.0, -1.0,],
        [3.0, -1.0, 0.5,],
        [0.5, 1.0, 1.0,],
        [1.0, 1.0, -1.0,],
    ]

    # This is the ideal output to train towards for each set
    # of input.
    valid_data = [1.0, -1.0, -1.0, 1.0]

    # The number of inputs is the amount of data used to make
    # the prediction.
    num_inputs = len(training_data[0])

    # Since the number of inputs is going to be hardcoded into
    # the model, we need to make sure that length of each of
    # the lists of input is the same length.
    assert all(len(item) == num_inputs for item in training_data)

    # We need an output datum to validate each list of input data.
    assert len(training_data) == len(valid_data)

    # The layer structure sets the number of layers and the
    # number of neurons in each layer. There is no specific
    # reason we are using three layers here. There is no
    # specific reason the first two layers have four neurons
    # here. The last layer, though, has only one neuron because
    # we want only one output value.
    layers = [4, 4, 1]

    # Create a neural network that accepts three inputs and has
    # two layers of four neurons to produce one output.
    mlp = MLP.from_io(num_inputs, layers)

    # Show what the untrained model produces.
    for x in training_data:
        result = mlp(x)
        x_label = ' '.join([f'{n:>4}' for n in x])
        print(f'{x_label} -> {result.data: }')

    # The training rate is the amount the weights and biases of
    # each neuron in the model are changed by the loss from the
    # training. Larger numbers accelerate training but risk
    # over shooting the optimum values, causing the model to
    # get worse.
    train_rate = -0.05

    # The number of iterations is the number of times training
    # data will be sent to the model.
    train_iter = 20

    # Run the training passes.
    print('---')
    mlp = train(mlp, training_data, valid_data, train_rate, train_iter)
    print('---')

    # Show what the trained model produces.
    for x in training_data:
        result = mlp(x)
        x_label = ' '.join([f'{n:>4}' for n in x])
        print(f'{x_label} -> {result.data: }')


main()
