# Ground-Truth MI: Continuous Activations with Clipped Feature

Let A be the invertible softplus of independent Gaussian coordinates, S the first coordinate, and Y=clip(T,-1,1) for the corresponding Gaussian channel T. Since (S,T) is an exchangeable bivariate normal, I(A;Y)=I(S;clip(T,-1,1))=I(clip(S,-1,1);T).

For the symmetric clipping limit c=1, define the lower-atom contribution

$$J(-c,\rho)=\int\phi(y)\Phi((-c-\rho y)/\sqrt{1-\rho^2})
\log[\Phi((-c-\rho y)/\sqrt{1-\rho^2})/\Phi(-c)]\,dy.$$

The upper atom has the same contribution by joint reflection symmetry.
On $-c<S<c$, integrate the Gaussian conditional KL against the prior.
Since $\int_{-c}^c(s^2-1)\phi(s)ds=-2c\phi(c)$, the result is

$$I(\operatorname{clip}(S,-c,c);Y)=2J(-c,\rho)
-\tfrac12(2\Phi(c)-1)\log(1-\rho^2)-\rho^2c\phi(c).$$

Independent nuisance variables add no MI.

Reference: **0.309096395726 nats**.

See [the full suite derivations](../../../benchmarks/neural-activations.md).
