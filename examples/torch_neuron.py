"""
torch_neuron
~~~~~~~~~~~~

A deconstructed neuron built with :mod:`torch`.
"""
import torch


def main() -> None:
    """The script mainline."""
    # You can do everything we just did with Value using torch.
    # Casting these to double to match the default float in Python.
    x0 = torch.Tensor([2.0]).double()
    x1 = torch.Tensor([0.0]).double()
    w0 = torch.Tensor([-3.0]).double()
    w1 = torch.Tensor([1.0]).double()
    b = torch.Tensor([6.8813735870195432]).double()

    # We are going to need gradients enabled on these because it's
    # kinda the whole point.
    x0.requires_grad = True
    w0.requires_grad = True
    x1.requires_grad = True
    w1.requires_grad = True
    b.requires_grad = True

    # Run the rest of the equation.
    n = x0 * w0 + x1 * w1 + b
    o = torch.tanh(n)

    # Show the output.
    print(f'output: {o.data.item():> .4f}')

    # Back propagate then show the back propagation.
    o.backward()
    print('---')
    print(f'x0: {x0.grad.item():> .4f}')
    print(f'w0: {w0.grad.item():> .4f}')
    print(f'x1: {x1.grad.item():> .4f}')
    print(f'w1: {w1.grad.item():> .4f}')


main()
