"""
explore_derivatives
~~~~~~~~~~~~~~~~~~~

Explore how changing values affects the final result.

Derivatives are used to set the gradients for the parameters
in a neural network. This script allows you to see the derivatives
of input, weight, and bias parameters with respect to the overall
function of a neuron. It also provides a visualization of the
interactions between the parameters.
"""
from argparse import ArgumentParser

from pjigrad import Value, visualize


def forward_pass(
    a: float = 0.0,
    b: float = 0.0,
    c: float = 0.0,
    m: float = 0.0,
    n: float = 0.0,
    o: float = 0.0,
    p: float = 0.0,
    x: float = 0.0,
    y: float = 0.0
) -> Value:
    """Perform the calculation of the deconstructed neuron."""
    # Create the initial values.
    va = Value(2.0 + a, 'a')
    vb = Value(-1.0 + b, 'b')
    vc = Value(0.1 + c, 'c')
    vx = Value(0.75 + x, 'x')
    vy = Value(0.5 + y, 'y')

    # Run the calculation.
    vm = va * vx + m if m else va * vx
    vn = vb * vy + n if n else vb * vy
    vo = vm + vn + o if o else vm + vn
    vp = vo + vc + p if p else vo + vc

    # Update the labels on the values created in the calculation.
    vm.label = 'm'
    vn.label = 'n'
    vo.label = 'o'
    vp.label = 'p'

    # Return the Value object created by the calculation.
    return vp


def main() -> None:
    """Script mainline."""
    p = ArgumentParser(description=(
        'Explore the derivatives of '
        'a deconstructed neuron. The '
        'equation is: '
        'p = m:(a * x) + n:(b * y) + c'
    ))
    p.add_argument(
        '-a', '--delta_a',
        help="The change in the a value.",
        type=float,
        default=0.0
    )
    p.add_argument(
        '-b', '--delta_b',
        help="The change in the b value.",
        type=float,
        default=0.0
    )
    p.add_argument(
        '-c', '--delta_c',
        help="The change in the c value.",
        type=float,
        default=0.0
    )
    p.add_argument(
        '-m', '--delta_m',
        help="The change in the m value.",
        type=float,
        default=0.0
    )
    p.add_argument(
        '-n', '--delta_n',
        help="The change in the n value.",
        type=float,
        default=0.0
    )
    p.add_argument(
        '-o', '--delta_o',
        help="The change in the o value.",
        type=float,
        default=0.0
    )
    p.add_argument(
        '-p', '--delta_p',
        help="The change in the p value.",
        type=float,
        default=0.0
    )
    p.add_argument(
        '-x', '--delta_x',
        help="The change in the x value.",
        type=float,
        default=0.0
    )
    p.add_argument(
        '-y', '--delta_y',
        help="The change in the y value.",
        type=float,
        default=0.0
    )
    p.add_argument(
        '-Z', '--visualize',
        action='store_true',
        help="View a node graph of the object."
    )
    args = p.parse_args()

    v0 = forward_pass()
    if args.delta_a:
        v1 = forward_pass(a=args.delta_a)
        da = (v1 - v0) / args.delta_a
        print('p = o:(m:(a * x) + n) + c')
        print('By rule: ∂a/∂p = ∂a/∂m * ∂m/∂o * ∂o/∂p = x * 1.0 * 1.0 = 0.75')
        print(f'∂a/∂p ~= {da.data}')

    if args.delta_b:
        v1 = forward_pass(b=args.delta_b)
        db = (v1 - v0) / args.delta_b
        print('p = o:(m + n:(b * y)) + c')
        print('By rule: ∂b/∂p = ∂y/∂n * ∂n/∂o * ∂o/∂p = b * 1.0 * 1.0 = -1.0')
        print(f'∂b/∂p ~= {db.data}')

    if args.delta_c:
        v1 = forward_pass(c=args.delta_c)
        dc = (v1 - v0) / args.delta_c
        print('p = o + c')
        print('By rule: ∂c/∂p = 1.0')
        print(f'∂c/∂p ~= {dc.data}')

    if args.delta_m:
        v1 = forward_pass(m=args.delta_m)
        dm = (v1 - v0) / args.delta_m
        print('p = o:(m + n) + c')
        print('By rule: ∂m/∂o * ∂o/∂p = 1.0 * 1.0 = 1.0')
        print(f'By calc: ∂m/∂p ~ {dm.data}')

    if args.delta_n:
        v1 = forward_pass(n=args.delta_n)
        dn = (v1 - v0) / args.delta_n
        print('p = o:(m + n) + c')
        print('By rule: ∂n/∂o * ∂o/∂p = 1.0 * 1.0 = 1.0')
        print(f'By calc: ∂n/∂p ~ {dn.data}')

    if args.delta_o:
        v1 = forward_pass(o=args.delta_o)
        do = (v1 - v0) / args.delta_o
        print('p = o + c')
        print('By rule: ∂o/∂p = 1.0')
        print(f'By calc: ∂o/∂p ~ {do.data}')

    if args.delta_p:
        v1 = forward_pass(p=args.delta_p)
        dp = (v1 - v0) / args.delta_p
        print('p = p')
        print('By rule: ∂p/∂p = 1.0')
        print(f'By calc: ∂p/∂p ~ {dp.data}')

    if args.delta_x:
        v1 = forward_pass(x=args.delta_x)
        dx = (v1 - v0) / args.delta_x
        print('p = o:(m:(a * x) + n) + c')
        print('By rule: ∂x/∂p = ∂a/∂m * ∂m/∂o * ∂o/∂p = x * 1.0 * 1.0 = 0.75')
        print(f'∂x/∂p ~= {dx.data}')

    if args.delta_y:
        v1 = forward_pass(y=args.delta_y)
        dy = (v1 - v0) / args.delta_y
        print('p = o:(m + n:(b * y)) + c')
        print('By rule: ∂y/∂p = ∂y/∂n * ∂n/∂o * ∂o/∂p = b * 1.0 * 1.0 = -1.0')
        print(f'∂y/∂p ~= {dy.data}')

    # Run a backward pass to generate the gradients and then
    # display the visualization of the neuron.
    if args.visualize:
        v0.backward()
        visualize(v0)


main()
