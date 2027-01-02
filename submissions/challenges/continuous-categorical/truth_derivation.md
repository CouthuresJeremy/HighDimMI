# Ground-Truth MI: Continuous Activations with Four Classes

The softplus map is injective, so the first latent Gaussian quartile B is recoverable. B is uniform on four equiprobable classes. The output C equals B with probability 0.85 and each other class with probability 0.05, independently of X given B. C is also uniform. Nominal codes preserve MI, so I(X;Y)=I(B;C)=log(4)+0.85 log(0.85)+0.15 log(0.05).

Reference: **0.798793430014 nats**.

See [the full suite derivations](../../../benchmarks/neural-activations.md) for the probabilistic construction and numerical method.
