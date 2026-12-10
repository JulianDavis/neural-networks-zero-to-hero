from nn import MLP


# Example of a very simple binary classifier
def main():

    # When we run our neural net on input[i] we expect to get the value of target[i] as an output
    inputs = [
        [2.0, 3.0, -1.0],
        [3.0, -1.0, 0.5],
        [0.5, 1.0, 1.0],
        [1.0, 1.0, -1.0],
    ]
    targets = [1.0, -1.0, -1.0, 1.0]

    n = MLP(3, [4, 4, 1])
    #       |   |  |  |
    #       |   |  |  '-- One output
    #       |   '--'-- Two layers of four
    #       '-- input count

    # -- Gradient descent --
    pass_count = 100
    for i in range(pass_count):
        # --  Forward pass  --
        predictions = [n(input) for input in inputs]

        # Mean squared error loss formula
        # For each prediction and "ground truth" of a target (the value as seen in the list of targets) subtract the ground
        # truth from the prediction to determine the "loss" value, then square it to drop the signedness so we're left with
        # only positive values. It doesn't need to be a square, it could be the absolute value.
        # If a prediction exactly matches the target value then you should get a loss value of zero.
        # The total loss is represented by the sum of all of our loss for each prediction
        loss = sum((prediction - target)**2 for target, prediction in zip(targets, predictions))

        # --  Backward pass  --
        # First reset the gradient to zero because gradient is a accumulation as a result of our backward pass.
        # Forgetting to reset the gradients to zero before doing the backward pass is a very common and simple mistake.
        for p in n.parameters():
            p.gradient = 0.0

        loss.backward()

        # --  Update  --
        # This is where we adjust our weights based on the results of the backward pass, this is where the "learning" is
        # reinforced and applied so that our predicted values get closer to our target values.
        for parameter in n.parameters():
            parameter.data += -0.1 * parameter.gradient

        # Print our loss value as we train, we want this to go down over time
        print(i, loss.data)
        # Print our predictions at the end of our training, we want these to be as close as possible to our target values
        if (i == pass_count - 1):
            print(predictions)

if __name__ == '__main__':
    main()
