# Ground-Truth MI: Four Hidden Digits

## Reduction to a known channel

Let $X \sim \mathcal{N}(0, I_{d_x})$ and $S = g(X)$, with $Y$ depending on $X$ only through $S$. By the chain rule,

$$I(X;Y) = I(X,S;Y) = I(S;Y) + I(X;Y \mid S) = I(S;Y),$$

because $S$ is a function of $X$ and $X - S - Y$ is a Markov chain. This holds for any measurable $g$.

## Sufficient statistic

Let $Q$ be a random orthonormal $d_x \times 4$ frame, independent of the rows. Then $Q^\top X \sim \mathcal{N}(0, I_4)$, so the bits $S_j = \mathbf{1}\{(Q^\top X)_j > 0\}$, $j=1,\dots,4$, are independent and fair.

## Channel

Each bit is flipped independently with probability $q = 0.15$ to give $S'_j$, and $Y = (\sum_{j=1}^{4} 2^{4-j} S'_j + U)/16$ with $U \sim \mathrm{Uniform}(0,1)$ independent. The four received bits are functions of $Y$, and $U$ carries no information about $X$, so $I(X;Y) = I(S;S')$. The four channels are independent and MI adds:

$$I(X;Y) = 4\,[\ln 2 + q\ln q + (1-q)\ln(1-q)] \approx 1.0817524 \text{ nats}.$$
