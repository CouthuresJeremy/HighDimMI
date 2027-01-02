# Ground-Truth MI: Magnitude-Only Sparse Activation

Let M be a Bernoulli(0.25) gate independent of S and Y, and A=M exp(S). M=1{A>0}, so I(A;Y)=I(M;Y)+I(A;Y|M). The first term is zero, the inactive conditional term is zero, and the active term is I(S;Y) because exp is invertible. Independent nuisance coordinates do not change the result. Hence I(X;Y)=0.25[-log(1-0.7^2)/2].

Reference: **0.084168069158 nats**.

See [the full suite derivations](../../../benchmarks/neural-activations.md) for the probabilistic construction and numerical method.
