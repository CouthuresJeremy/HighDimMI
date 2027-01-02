# Ground-Truth MI: Complementary ReLU Neurons

The pair A+=(S)_+ and A-=(-S)_+ determines S=A+-A-. Y is the Gaussian channel of S with rho=0.7. Independent ReLU nuisances add no MI by the chain rule, and Y is independent of the pair given S. Thus I(X;Y)=I(S;Y)=-log(1-rho^2)/2.

Reference: **0.336672276632 nats**.

See [the full suite derivations](../../../benchmarks/neural-activations.md) for the probabilistic construction and numerical method.
