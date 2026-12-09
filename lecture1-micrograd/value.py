import math


class Value:
    def __init__(self, data, children=(), op=''):
        self.data = data
        self.gradient = 0.0
        self._backward = lambda: None
        self.previous = set(children)
        self.operation = op

    def exp(self):
        x = self.data
        result = Value(math.exp(x), (self, ), 'exp')

        def _backward():
            self.gradient += result.data * result.gradient

        result._backward = _backward
        return result

    def tanh(self):
        x = self.data
        # Single-exponent form: (e^(2x) - 1) / (e^(2x) + 1)
        t = (math.exp(2*x) - 1)/(math.exp(2*x) + 1)
        tanh = Value(t, (self, ), 'tanh')

        def _backward():
            self.gradient += (1 - t**2) * tanh.gradient

        tanh._backward = _backward
        return tanh

    def backward(self):
        topo = []
        visited = set()

        def build_topo(val):
            if val not in visited:
                visited.add(val)
                for child in val.previous:
                    build_topo(child)
                topo.append(val)

        build_topo(self)

        self.gradient = 1.0
        for node in reversed(topo):
            node._backward()

    def __add__(self, other):
        # If other wasn't a Value type then coerce it into once
        other = other if isinstance(other, Value) else Value(other)
        sum = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.gradient += 1.0 * sum.gradient # This is applying "chain rule"
            other.gradient += 1.0 * sum.gradient

        sum._backward = _backward
        return sum

    def __mul__(self, other):
        # If other wasn't a Value type then coerce it into once
        other = other if isinstance(other, Value) else Value(other)
        product = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.gradient += other.data * product.gradient
            other.gradient += self.data * product.gradient

        product._backward = _backward
        return product

    def __pow__(self, other):
        assert isinstance(other, (int, float)), 'only supporting int/float powers for now'
        result = Value(self.data**other, (self, ), f'**{other}')

        def _backward():
            # Apply the 'Power Rule' from 'Deriviate Rules' as a part of the 'Chain Rule' (I think?)
            self.gradient += other * (self.data ** (other - 1)) * result.gradient
        result._backward = _backward
        return result

    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other ** -1

    def __sub__(self, other):
        return self + (-other)

    def __repr__(self):
        return f'Value(data={self.data})'
