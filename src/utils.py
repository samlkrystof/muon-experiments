from torch import nn


def transform_unknown_args(unknown_args: list[str]) -> dict[str, str]:
    """Transform command line arguments to a dictionary with type conversion.

    Args:
        unknonw_args: List of command line arguments

    Returns:
        Dictionary with converted values
    """

    def convert_value(value: str):
        """Convert string value to appropriate type."""
        if value.lower() in ("true", "false"):
            return value.lower() == "true"

        try:
            return int(value)
        except ValueError:
            pass

        try:
            return float(value)
        except ValueError:
            pass

        return value

    args = {}
    idx = 0
    while idx < len(unknown_args):
        if unknown_args[idx].startswith("--"):
            key = unknown_args[idx][2:]
            if idx + 1 < len(unknown_args) and not unknown_args[idx + 1].startswith(
                "--"
            ):
                args[key] = convert_value(unknown_args[idx + 1])
                idx += 2
            else:
                args[key] = True
                idx += 1
        else:
            idx += 1

    return args


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
