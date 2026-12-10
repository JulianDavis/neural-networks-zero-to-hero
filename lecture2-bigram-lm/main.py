# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.5.5",
#     "torch>=2.15.0",
# ]
# ///
import torch
import torch.nn.functional as F

# Example bigram character language model
# Goal: create a neural network that receives a single character as input, fed into a neural network of weights, which
# then produces the probability distribution over the next character in the sequence.
def main():
    # All names from names.txt
    names = open('names.txt', 'r').read().splitlines()
    # All unique characters in names, should be the alphabet a-z
    chars = sorted(list(set(''.join(names))))
    # A mapping of each char to its index in the alphabet, starting at 1
    char_index = {ch:i+1 for i,ch in enumerate(chars)}
    # Special character that represents the beginning or end of a name
    char_index['.'] = 0

    # Create training set of all bigrams
    # referred to as xs and ys respectively
    # JD: Targets are referred to as "labels" in the video, they are expected characters that follow any given input
    # based on the real data we trained on.
    inputs, targets = [], []

    for name in names:
        # Create a list of characters for each name and mark the beginning and end of the word with special characters
        characters = ['.'] + list(name) + ['.']
        # Split the characters up into bigrams, including the special beginning and end characters
        for bg1, bg2 in zip(characters, characters[1:]):
            input = char_index[bg1]
            target = char_index[bg2]
            inputs.append(input)
            targets.append(target)

    # use lower case tensor for a dtype of int, otherwise Tensor will give a dtype of float
    inputs = torch.tensor(inputs)
    targets = torch.tensor(targets)
    input_count = inputs.nelement()

    # Randomly initialize 27 neurons' weights, each neuron receives 27 input
    # JD: You could provide a torch generator here with a seed that matches the video if you care to have results that
    # match his exactly. Why are there 27 neurons? I understand the 27 inputs obviously but in the video he never makes
    # it clear why he chose 27 neurons, could there be more or less? Was it arbitrary?
    weights = torch.randn((27, 27), requires_grad=True)

    # --  Gradient Descent  --
    pass_count = 200
    for i in range(pass_count):
        # --  Forward Pass --
        # Use one hot encoding to create a vector of zeroes with a single one representing the character index into the
        # alphabet for the predicted value based on a target. This will be the input to the neural net
        # 27 == 26 characters of the alphabet + 1 for '.' to mark the beginning and end or boundary
        # JD: Instead of casting to float should this just be a capital 'T' Tensor instead?
        encoded_inputs = F.one_hot(inputs, num_classes=27).float()

        # Use the matrix multiplication operator
        logits = encoded_inputs @ weights # predict log-counts
        # The next two lines combined represent what is known as a "Softmax activation function". This is a way of taking
        # outputs of a neural net layer and making them a probability distribution. They will always be positive and sum to
        # 1.
        counts = logits.exp()
        # Probabilities for the next character, probabilities are just counts "normalized"
        probabilities = counts / counts.sum(1, keepdims=True)
        loss = -probabilities[torch.arange(input_count), targets].log().mean()
        # Incentivize the weights to be near-zero with "label smoothing". This is called "regularization". Square the
        # weights to remove signedness. 0.01 is the "regularization strength" and it could be different.
        loss += 0.01*(weights**2).mean()
        print(loss.item())

        # --  Backward Pass  --
        # JD: He refers to weights as gradients and uses them interchangeably
        # Zero the gradient
        weights.grad = None

        loss.backward()

        # --  Update  --
        weights.data += -50 * weights.grad

if __name__ == '__main__':
    main()
