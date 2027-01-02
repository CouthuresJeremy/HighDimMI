# Ground-Truth MI: Low-Intrinsic-Dimension ReLU Network

Let r=min(4,floor(d_x/2)), L standard normal in r dimensions and Q an orthonormal-column frame with floor(d_x/2) rows. A first signed ReLU layer recovers L from paired differences. A second signed ReLU layer similarly recovers QL from its differences. Since Q^T Q=I, recover L exactly; any odd extra neuron is a function of L. The Gaussian output depends only on L1 (rho=0.7) and independent noise, so I(X;Y)=I(L;Y)=I(L1;Y)=-log(1-rho^2)/2.

Reference: **0.336672276632 nats**.

See [the full suite derivations](../../../benchmarks/neural-activations.md) for the probabilistic construction and numerical method.
