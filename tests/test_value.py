"""
test_value
~~~~~~~~~~

Unit tests for :mod:`pjigrad.value`.
"""
import math

from pjigrad import value as val


def test__init():
    """When initialized with a float, pjigrad.value.Value
    should return a Value object with float stored as the
    data attribute. The rest of the attributes should be
    the defaults.
    """
    v = val.Value(3.0)
    assert isinstance(v, val.Value)
    assert v.data == 3.0
    assert v._prev == set()
    assert v._op == ''
    assert v.label == ''
    assert v.grad == 0.0
    assert v._backward is val._backward


def test__init_with__prev_list():
    """If _prev is initialized with a list object, pjigrad.value.Value
    should convert it to a set object before storing it as _prev.
    """
    v0 = val.Value(1.0)
    v1 = val.Value(3.0)
    v2 = val.Value(2.0, _prev=[v0, v1])
    assert val.compare_prev(v2._prev, {v0, v1})


def test_astuple():
    """When called, pjigrad.value.Value.astuple() should return a
    tuple with all the attributes of the class ready for JSON
    serialization.
    """
    attrs = (2.3, 'v', 1.4)
    v = val.Value(*attrs)
    assert v.astuple() == attrs


class TestOperations:
    def test_addition(self):
        """When performing addition, pjigrad.value.Value should
        return the sum Value object.
        """
        a = val.Value(1.0, label='a')
        b = val.Value(2.0, label='b')
        v = a + b
        assert v.data == 3.0
        assert val.compare_prev(v._prev, {a, b})
        assert v._op == '+'
        assert v.label == 'a+b'

    def test_exponentiation(self):
        """When performing exponentiation, pjigrad.value.Value
        should return the resulting Value object.
        """
        a = val.Value(2.0, label='a')
        v = a.exp()

        # In theory, this should be the same as v.data == math.e ** a.data
        # but a note in the math docs mentions that math.exp() is more
        # accurate than math.e ** x. I'm guessing this is a floating
        # point issue, but I'm not sure.
        assert v.data == math.exp(a.data)

        assert val.compare_prev(v._prev, {a,})
        assert v._op == 'exp'
        assert v.label == 'a_exp'

    def test_multiplication(self):
        """When performing multiplication, pjigrad.value.Value should
        return the product Value object.
        """
        a = val.Value(3.0, label='a')
        b = val.Value(2.0, label='b')
        v = a * b
        assert v.data == 6.0
        assert val.compare_prev(v._prev, {a, b})
        assert v._op == '*'
        assert v.label == 'a*b'

    def test_negation(self):
        """When performing a unary negation, pjigrad.value.Value
        should return the negated Value object.
        """
        v0 = val.Value(3.0, label='spam')
        v = -v0
        assert v.data == -3.0
        assert val.compare_prev(v._prev, {v0, val.Value(-1.0, label='-1.0')})
        assert v._op == '*'
        assert v.label == 'spam*-1.0'

    def test_power(self):
        """When raising to an exponent, pjigrad.value.Value should
        return the resulting Value object.
        """
        a = val.Value(3.0, label='a')
        b = 2.0
        v = a ** b
        assert v.data == 9.0
        assert val.compare_prev(v._prev, {a,})
        assert v._op == '**2.0'
        assert v.label == 'a**2.0'

    def test_rsub_with_float(self):
        """When subtracting a Value object from a float,
        pjigrad.value.Value should return the correct
        difference as a Value object.
        """
        v0 = val.Value(6.0, label='a')
        v = 10.0 - v0
        assert v.data == 4.0
        assert val.compare_prev(v._prev, {
            val.Value(-6.0, _prev={
                v0,
                val.Value(-1.0, label='-1.0')
            }, label='a*-1.0', _op='*'),
            val.Value(10.0, label='10.0')
        })
        assert v._op == '+'
        assert v.label == '10.0+a*-1.0'

    def test_tanh(self):
        """When performing tanh, pjigrad.value.Value should
        return the resulting Value object.
        """
        a = val.Value(0.25, label='a')
        v = a.tanh()
        assert round(v.data, 4) == 0.2449
        assert val.compare_prev(v._prev, {a,})
        assert v._op == 'tanh'
        assert v.label == 'a_tanh'
