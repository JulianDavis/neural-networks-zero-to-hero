import random

from value import Value


class Neuron:

    def __init__(self, input_count):
        self.weight = [Value(random.uniform(-1, 1)) for _ in range(input_count)]
        self.bias = Value(random.uniform(-1, 1))

    def __call__(self, x):
        # z = w · x + b
        zip(self.weight, x)
        activation = sum((weight * input for weight, input in zip(self.weight, x)), self.bias)
        result = activation.tanh()
        return result

    def parameters(self):
        return self.weight + [self.bias]

class Layer:

    def __init__(self, input_count, neuron_count):
        self.neurons = [Neuron(input_count) for _ in range (neuron_count)]

    def __call__(self, x):
        output = [n(x) for n in self.neurons]
        return output[0] if len(output) == 1 else output

    def parameters(self):
        return [param for neuron in self.neurons for param in neuron.parameters()]

class MLP:
    # Is neurons_count actually layer_count? I don't know what this is...
    def __init__(self, input_count, neurons_count):
        size = [input_count] + neurons_count
        self.layers = [Layer(size[i], size[i+1]) for i in range(len(neurons_count))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [param for layer in self.layers for param in layer.parameters()]
