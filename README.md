# neural-network-from-scratch

A two-layer neural network in plain NumPy that reads handwritten digits.

## How it works

One hidden ReLU layer and a softmax output, trained by mini-batch gradient descent with hand-written backpropagation.

## Run

```bash
pip install -r requirements.txt
python main.py
python -m unittest
```

## Example output

```
test accuracy 0.967
```

## Limitations

Works on small 8x8 images only.
