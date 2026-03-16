# MNIST Digit Classifier

## Task
Build a `DigitClassifier` that accepts an algorithm parameter (`cnn`, `rf`, `rand`) and classifies 28x28x1 handwritten digit images through a uniform interface.

## Solution
Strategy pattern with an abstract `DigitClassificationInterface` and three implementations:
- **CNNClassifier** — PyTorch convolutional network, input: 28x28x1 tensor
- **RandomForestClassifier_** — scikit-learn RF, input: flattened 784-element vector
- **RandomClassifier** — random baseline, input: 10x10 center crop

`DigitClassifier` is a facade that routes to the selected algorithm. Each model handles its own input preprocessing internally, so the external API is always `predict(28x28x1) -> int`.

## Usage
```bash
pip install -r requirements.txt
python digit_classifier.py
```
