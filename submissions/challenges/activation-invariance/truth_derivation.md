# Ground-Truth MI: Invertible Activation Invariance

The Gaussian coordinates are independently transformed by softplus or softplus composed with leaky ReLU (negative slope 0.1). Each transformation is invertible in exact arithmetic. The dense standardized sum S is standard normal and recoverable from X. The output depends only on S and independent Gaussian noise, with rho=0.7, giving I(X;Y)=I(S;Y)=-log(1-rho^2)/2.

Reference: **0.336672276632 nats**.

See [the full suite derivations](../../../benchmarks/neural-activations.md) for the probabilistic construction and numerical method.
