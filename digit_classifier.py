"""MNIST Digit Classifier with pluggable algorithm support.

Provides an abstract interface for digit classification and three concrete
implementations: CNN (PyTorch), Random Forest (scikit-learn), and a random
baseline.  The DigitClassifier facade accepts an algorithm name and
delegates prediction through a uniform API.
"""

from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier as SklearnRFC


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------


class DigitClassificationInterface(ABC):
    """Interface that every digit-classification model must implement.

    Parameters
    ----------
    image : np.ndarray
        Raw 28x28x1 grayscale image (dtype float, values in [0, 1]).

    Returns
    -------
    int
        Predicted digit (0-9).
    """

    @abstractmethod
    def train(self, data, labels) -> None:
        """Train the model.  Not required for this task."""
        raise NotImplementedError("Training is not implemented.")

    @abstractmethod
    def predict(self, image: np.ndarray) -> int:
        """Return a predicted digit for a 28x28x1 numpy image."""
        ...


# ---------------------------------------------------------------------------
# CNN classifier (PyTorch)
# ---------------------------------------------------------------------------


class _SimpleCNN(nn.Module):
    """Minimal convolutional network for 28x28 single-channel images."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class CNNClassifier(DigitClassificationInterface):
    """Digit classifier backed by a simple CNN (PyTorch).

    The model weights are randomly initialised (untrained).
    """

    def __init__(self) -> None:
        self._model = _SimpleCNN()
        self._model.eval()

    def train(self, data, labels) -> None:
        raise NotImplementedError("Training is not implemented.")

    def predict(self, image: np.ndarray) -> int:
        """Predict a digit from a 28x28x1 numpy array.

        Converts the image to a PyTorch tensor of shape (1, 1, 28, 28),
        performs a forward pass, and returns the argmax class index.
        """
        # image: (28, 28, 1) -> tensor (1, 1, 28, 28)
        tensor = torch.from_numpy(image.astype(np.float32).reshape(1, 1, 28, 28))
        with torch.no_grad():
            logits = self._model(tensor)
        return int(torch.argmax(logits, dim=1).item())


# ---------------------------------------------------------------------------
# Random Forest classifier (scikit-learn)
# ---------------------------------------------------------------------------


class RandomForestClassifier_(DigitClassificationInterface):
    """Digit classifier backed by a scikit-learn RandomForestClassifier.

    Because training is out of scope, the forest is fitted on a small set of
    dummy data so that ``predict`` is callable.
    """

    def __init__(self) -> None:
        self._model = SklearnRFC(n_estimators=10, random_state=42)
        # Fit on dummy data (one sample per class) so predict() works.
        dummy_X = np.random.RandomState(0).rand(10, 784)
        dummy_y = np.arange(10)
        self._model.fit(dummy_X, dummy_y)

    def train(self, data, labels) -> None:
        raise NotImplementedError("Training is not implemented.")

    def predict(self, image: np.ndarray) -> int:
        """Predict a digit from a 28x28x1 numpy array.

        Flattens the image to a 784-element vector and delegates to the
        underlying RandomForestClassifier.
        """
        flat = image.reshape(1, 784).astype(np.float64)
        return int(self._model.predict(flat)[0])


# ---------------------------------------------------------------------------
# Random classifier (baseline)
# ---------------------------------------------------------------------------


class RandomClassifier(DigitClassificationInterface):
    """Baseline that ignores the image content and returns a random digit."""

    def train(self, data, labels) -> None:
        raise NotImplementedError("Training is not implemented.")

    def predict(self, image: np.ndarray) -> int:
        """Predict a digit from a 28x28x1 numpy array.

        Extracts the centre 10x10 crop (as specified) and returns a random
        integer between 0 and 9.
        """
        # Centre crop: rows 9:19, cols 9:19
        _crop = image[9:19, 9:19, :]  # noqa: F841 – kept to satisfy spec
        return int(np.random.randint(0, 10))


# ---------------------------------------------------------------------------
# Facade
# ---------------------------------------------------------------------------

_ALGORITHM_REGISTRY: dict[str, type[DigitClassificationInterface]] = {
    "cnn": CNNClassifier,
    "rf": RandomForestClassifier_,
    "rand": RandomClassifier,
}


class DigitClassifier:
    """High-level classifier that delegates to a chosen algorithm.

    Parameters
    ----------
    algorithm : str
        One of ``"cnn"``, ``"rf"``, or ``"rand"``.

    Example
    -------
    >>> clf = DigitClassifier("rand")
    >>> prediction = clf.predict(np.zeros((28, 28, 1)))
    >>> 0 <= prediction <= 9
    True
    """

    def __init__(self, algorithm: str) -> None:
        if algorithm not in _ALGORITHM_REGISTRY:
            raise ValueError(
                f"Unknown algorithm '{algorithm}'. "
                f"Choose from: {sorted(_ALGORITHM_REGISTRY)}"
            )
        self._algorithm_name = algorithm
        self._model: DigitClassificationInterface = _ALGORITHM_REGISTRY[algorithm]()

    def predict(self, image: np.ndarray) -> int:
        """Return a predicted digit (0-9) for a 28x28x1 numpy image."""
        return self._model.predict(image)

    def __repr__(self) -> str:
        return f"DigitClassifier(algorithm='{self._algorithm_name}')"


# ---------------------------------------------------------------------------
# Quick smoke-test when executed directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    dummy_image = np.random.rand(28, 28, 1).astype(np.float32)

    for algo in ("cnn", "rf", "rand"):
        clf = DigitClassifier(algo)
        pred = clf.predict(dummy_image)
        print(f"{clf!r}  ->  predicted digit: {pred}")
