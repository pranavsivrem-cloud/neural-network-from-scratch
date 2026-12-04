# Neural network from scratch in Python

This project trains two scalar weights on a single example. The script uses built-in Python operations to show every step of the forward pass, backpropagation, and gradient descent.

## Run the example

From the directory containing `nt1.py`, run:

```sh
python nt1.py
```

Use Python 3. On Windows, `py -3 nt1.py` also works if the Python launcher is installed. No third-party packages are required. Enter these values one at a time.

| Prompt | Value |
| --- | ---: |
| Input | 2 |
| Weight 1 | 2 |
| Weight 2 | 3 |
| Target | 15 |
| Learning rate | 0.001 |

The script runs 200 epochs, numbered 0 through 199.

## Forward pass

```mermaid
flowchart LR
    X["Input x"] --> H["Hidden value h = x × w1"]
    H --> Y["Prediction y = h × w2"]
    Y --> L["Squared error L = (y − target)^2"]
    T["Target"] --> L
```

The two stages multiply the input by their respective weights. Before training, the hidden value is 4, the prediction is 12, and the squared error is 9.

## Backpropagation and weight updates

```mermaid
flowchart TD
    F["Compute h, y, and loss"] --> D["Differentiate loss with respect to y"]
    D --> G["Use the chain rule to find both weight gradients"]
    G --> U["Update both weights using those gradients"]
    U --> Q{"200 updates complete?"}
    Q -->|No| F
    Q -->|Yes| P["Compute and print the prediction with the updated weights"]
```

Let $t$ be the target. Squaring the residual $y-t$ gives the loss $L=(y-t)^2$. Differentiating the square gives $partial L/partial y=2(y-t)$. The chain rule multiplies the derivatives along each path from a weight to the loss.

| Weight | Path to the prediction | Loss gradient |
| --- | --- | --- |
| $w_1$ | $partial h/partial w_1=x$ and $partial y/partial h=w_2$ | $partial L/partial w_1=2(y-t)w_2x$ |
| $w_2$ | $partial y/partial w_2=h$ | $partial L/partial w_2=2(y-t)h$ |

Gradient descent applies $wleftarrow w-eta,partial L/partial w$, where $eta$ is the learning rate. The script computes both gradients from the same forward pass before changing either weight.

At epoch 0, $partial L/partial y=-6$. The gradients for $w_1$ and $w_2$ are $-36$ and $-24$. With a learning rate of $0.001$, the weights become $2.036$ and $3.024$. The next forward pass evaluates $2	imes2.036	imes3.024approx12.313728$.

## Verified training results

Each epoch row contains the prediction and loss from before that epoch's weight update. The final prediction uses the weights after all 200 updates.

| Epoch | Prediction | Squared error |
| ---: | ---: | ---: |
| 0 | 12.0 | 9.0 |
| 1 | 12.313728000000001 | 7.216057257983994 |
| 2 | 12.600751393358388 | 5.756393876471715 |
| 199 | 14.999999999992324 | 5.89154172187145e-23 |

**Final prediction** is `14.999999999993296`, about $6.7	imes10^{-12}$ below the target.

## Terms used in the script

| Term | Meaning here |
| --- | --- |
| Input and target | The number fed to the model and the desired output for that number. |
| Weight | A trainable multiplier that controls how a value passes to the next stage. |
| Hidden value | The intermediate result `h` between the input and prediction. |
| Forward pass | The calculation that turns the input and current weights into a prediction. |
| Residual and loss | The residual is prediction minus target. The loss squares that difference. |
| Derivative and gradient | A derivative gives the local rate of change. The gradient collects the loss derivatives for both weights. |
| Chain rule | The calculus rule that multiplies derivatives through connected operations. |
| Backpropagation | Computing the loss derivatives for earlier weights by working backward from the output. |
| Gradient descent | Updating weights in the direction opposite the gradient. |
| Learning rate | The factor that scales each update. Very small values can slow progress, while large values can overshoot or diverge. |
| Epoch | One pass through the training data. With one example, each epoch produces one update. |
| Bias and activation | A bias is a trainable offset. A nonlinear activation transforms a layer's output and lets a network represent nonlinear relationships. This script uses neither. |

## Limitations

- The model reduces to $y=x(w_1w_2)$, a line through the origin. Two weights give the same prediction whenever their product matches. For instance, $2.5	imes3$ and $1.5	imes5$ both fit the training example exactly in real arithmetic.
- The near-zero training loss measures fit on the single observed example. There is no held-out data to measure performance on unseen examples.
- The loop always makes 200 updates. It has no convergence check or early stopping, and extreme inputs or learning rates can lead to unstable updates.
- Python floats have finite precision, and training stops after a finite number of updates.

## Learning roadmap

1. Keep the input, initial weights, and target fixed. Compare learning rates of `0.0001`, `0.001`, and `0.01` over 200 epochs. Record the epoch 1 and final losses to see how the step size affects progress.
2. Check one gradient numerically. Perturb $w_1$ by $+epsilon$ and $-epsilon$, keep $w_2$ fixed, and compare the centered difference $(L(w_1+epsilon)-L(w_1-epsilon))/(2epsilon)$ with the hand-derived gradient.
3. Train on several points from a line with a nonzero intercept, such as $y=2x+3$. Add a bias, average squared error across the training examples, and evaluate on held-out points.
4. Move to a nonlinear dataset. Add a hidden layer with a nonlinear activation, then derive its gradients before trying automatic differentiation.