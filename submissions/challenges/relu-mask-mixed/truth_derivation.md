# Ground-Truth MI: ReLU Mask with Mixed Feature

Y=C exp(G) with independent standard normal G, so C=1{Y>0} almost surely.

Let $S$ be standard normal, $A=\max(S,0)$; its mask $B=1\{A>0\}$
is a fair bit. Set $C=B\oplus F$ with independent
$F\sim\operatorname{Bernoulli}(0.05)$. Given B, neither active magnitude
nor the independent nuisance neurons give additional information about C.
The output innovation is independent given C, and Y determines C.
By the chain rule, $I(X;Y)=I(B;C)=\ln 2+0.05\ln(0.05)+0.95\ln(0.95)$.


Reference: **0.494631937214 nats**.

See [the full suite derivations](../../../benchmarks/neural-activations.md) for the probabilistic construction and numerical method.
