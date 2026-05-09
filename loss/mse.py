"""Mean Squared Error loss."""


class MSELoss:
    """Mean Squared Error loss: L = mean((pred - target)^2)."""

    def __call__(self, pred, target):
        return ((pred - target) ** 2).mean()
