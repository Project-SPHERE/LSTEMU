# Model files

`reference.pt` and `standalone.pt` hold the weights and the configuration of
the two released models (residual heads, 4.33 M parameters each). They load
with `torch.load(..., weights_only=True)`.
