# Ground-Truth MI: Rare ReLU Activations

Set b=Phi^{-1}(0.99) and rho=0.7 in the censored Gaussian theorem below.

With independent standard normals $S,E$, let $Y=\rho S+\sqrt{1-\rho^2}E$,
$A=\max(S-b,0)$, $p=\Phi(b)$ and
$q(y)=\Phi((b-\rho y)/\sqrt{1-\rho^2})$. The atom contribution is

$$J(b,\rho)=\int\phi(y)q(y)\log(q(y)/p)\,dy.$$

When $A>0$ the latent score is known. Its KL contribution integrates
$\phi(s)[-\log(1-\rho^2)+\rho^2(s^2-1)]/2$ over $s>b$.
Since $\int_b^\infty (s^2-1)\phi(s)ds=b\phi(b)$,

$$I(A;Y)=J(b,\rho)-\tfrac12(1-\Phi(b))\log(1-\rho^2)+\tfrac12\rho^2b\phi(b).$$

Independent nuisance neurons leave MI unchanged.


Reference: **0.0192034392036 nats**.

See [the full suite derivations](../../../benchmarks/neural-activations.md) for the probabilistic construction and numerical method.
