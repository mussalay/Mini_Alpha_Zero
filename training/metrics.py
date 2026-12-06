
import torch


class ChessMetrics:

    def __init__(self):
        self.reset()

    def reset(self):

        self.total = 0

        self.loss_sum = 0.0
        self.policy_loss_sum = 0.0
        self.value_loss_sum = 0.0

        self.top1_correct = 0
        self.top5_correct = 0

        self.absolute_error = 0.0
        self.squared_error = 0.0

    @torch.no_grad()
    def update(
        self,
        policy,
        value,
        y_policy,
        y_value,
        loss,
        policy_loss,
        value_loss
    ):

        batch_size = y_policy.size(0)

        self.total += batch_size

        self.loss_sum += loss.item() * batch_size

        self.policy_loss_sum += (
            policy_loss.item() * batch_size
        )

        self.value_loss_sum += (
            value_loss.item() * batch_size
        )

        # Top-1 Accuracy
        predictions = policy.argmax(dim=1)

        self.top1_correct += (
            predictions == y_policy
        ).sum().item()

        # Top-5 Accuracy
        top5 = policy.topk(5, dim=1).indices

        self.top5_correct += (
            top5 == y_policy.unsqueeze(1)
        ).any(dim=1).sum().item()

        # Value metrics
        errors = value - y_value

        self.absolute_error += (
            errors.abs().sum().item()
        )

        self.squared_error += (
            errors.square().sum().item()
        )

    def compute(self):

        return {
            "loss": self.loss_sum / self.total,

            "policy_loss":
                self.policy_loss_sum / self.total,

            "value_loss":
                self.value_loss_sum / self.total,

            "top1":
                self.top1_correct / self.total,

            "top5":
                self.top5_correct / self.total,

            "mae":
                self.absolute_error / self.total,

            "mse":
                self.squared_error / self.total
        }
