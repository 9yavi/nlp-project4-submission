"""Select, save and reload the final two NLLB decoder blocks."""

from hashlib import sha256


WEIGHTS = "decoder-blocks.safetensors"


def final_decoder_parameters(model):
    layers = model.model.decoder.layers
    if len(layers) < 2:
        raise ValueError("expected at least two NLLB decoder blocks")
    selected = {id(parameter) for layer in layers[-2:] for parameter in layer.parameters()}
    parameters = {name: parameter for name, parameter in model.named_parameters() if id(parameter) in selected}
    prefixes = tuple(f"model.decoder.layers.{index}." for index in range(len(layers) - 2, len(layers)))
    if not parameters or not all(name.startswith(prefixes) for name in parameters):
        raise ValueError("checkpoint layout differs from the expected NLLB decoder")
    return parameters


def freeze_except_final_decoder(model):
    selected = final_decoder_parameters(model)
    model.requires_grad_(False)
    for parameter in selected.values():
        parameter.requires_grad_(True)
    return selected


def parameter_digest(parameters):
    """Hash each named parameter's raw bytes in sorted name order."""
    import torch

    digest = sha256()
    for name, parameter in sorted(parameters.items()):
        tensor = parameter.detach().to(device="cpu").contiguous().reshape(-1).view(torch.uint8)
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(memoryview(tensor.numpy()).cast("B"))
    return digest.hexdigest()


def save_partial_weights(model, directory):
    from safetensors.torch import save_file

    weights = {name: value.detach().cpu().contiguous() for name, value in final_decoder_parameters(model).items()}
    save_file(weights, directory / WEIGHTS)


def load_partial_weights(model, directory):
    import torch
    from safetensors.torch import load_file

    parameters = final_decoder_parameters(model)
    weights = load_file(directory / WEIGHTS)
    if parameters.keys() != weights.keys():
        raise ValueError("partial checkpoint must contain exactly the final two decoder blocks")
    if any(parameter.shape != weights[name].shape or parameter.dtype != weights[name].dtype
           for name, parameter in parameters.items()):
        raise ValueError("partial checkpoint parameter shapes or dtypes differ from the pinned model")
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(weights[name])
    return model
