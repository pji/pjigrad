"""
viz
~~~

Tools for visualizing :mod:`pjigrad`.
"""
from pathlib import Path

import cv2
import numpy as np
from graphviz import Digraph  # type: ignore

from pjigrad.value import Value


def trace(root: Value) -> tuple[set[Value], set[tuple[Value, Value]]]:
    """Build a set of all nodes and edges in a graph."""
    nodes, edges = set(), set()

    def build(v: Value) -> None:
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child)

    build(root)
    return nodes, edges


def draw_dot(root: Value) -> Digraph:
    """Create a node graph of a :class:`pjigrad.Value` object."""
    dot = Digraph(format='svg', graph_attr={'rankdir': 'LR'})

    nodes, edges = trace(root)
    for n in nodes:
        uid = str(id(n))

        # Create a rectangular "record" node for each value in
        # the graph.
        dot.node(
            name=uid,
            label='{ %s | %.4f | grad %.4f}' % (n.label, n.data, n.grad),
            shape='record'
        )

        # If the Value was created by an operation, create an
        # op node for it. Then connect this node to it.
        if n._op:
            dot.node(name=uid + n._op, label=n._op)
            dot.edge(uid + n._op, uid)

    # Connect the first child node to the op node of the second.
    for n0, n1 in edges:
        n0_uid = str(id(n0))
        n1_uid = str(id(n1))
        dot.edge(n0_uid, n1_uid + n1._op)

    return dot


def visualize(v: Value) -> None:
    """View a node graph of a :class:`pjigrad.Value` object.

    :param v: The :class:`pjigrad.Value` object to graph.
    :returns: A :class:`NoneType` object.
    :rtype: None
    """
    # Create the node graph of the object.
    graph = draw_dot(v)

    # Render the graph to image data and covert that to an image array.
    b = bytearray(graph.pipe(format='png'))
    a = np.frombuffer(b, dtype=np.uint8)
    img = cv2.imdecode(a, cv2.IMREAD_COLOR)

    # Remove the possibility of a None in img to keep mypy happy.
    if img is None:
        raise TypeError('You need something to visualize.')

    # Open a window to view the image array.
    cv2.imshow('Value Visualization', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
