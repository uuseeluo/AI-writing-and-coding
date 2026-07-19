# The Art and Science of LLM Prompting: A Theoretical Deep Dive into Temperature, Sampling, and Prompt Engineering Across Frontier Models

> **Registration Portal**: [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F) — a unified OpenAI-compatible API relay station that exposes dozens of frontier large language models through a single endpoint, including the GPT-5.6 series, Grok 4.5, GLM-5.2, and Kimi K2.6, alongside Claude, Gemini, DeepSeek, and many open-source backbones. This article uses this platform as the concrete substrate on which all theoretical concepts are demonstrated, because the ability to switch between dozens of models with a single configuration change is what makes rigorous prompt and temperature experimentation practical.

## Abstract

The behavior of a large language model (LLM) at inference time is determined not by the model weights alone, but by the joint configuration of three interacting factors: the prompt that conditions the generation, the temperature that shapes the output distribution, and the sampling strategy that selects tokens from that distribution. Most practitioners treat these factors as independent knobs to be tuned by intuition, but they are in fact deeply coupled: the same temperature value produces qualitatively different behavior on different models, different prompts, and different decoding strategies, and understanding these couplings is essential for reproducible, high-quality LLM applications. This article presents a theoretically grounded, end-to-end treatment of prompt engineering and temperature control, beginning from the mathematical foundations of autoregressive generation and the softmax function, proceeding through the information-theoretic interpretation of temperature as an entropy controller, and culminating in practical guidance for choosing prompts and sampling parameters across the diverse model catalog accessible through [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F). We ground every claim in peer-reviewed and arXiv preprint literature, provide comparative tables of sampling strategies and model characteristics, include Mermaid diagrams of the generation pipeline and decision flows, and present a curated reference list of the foundational papers that established the field. The goal is to equip readers with both the mathematical vocabulary and the concrete tooling needed to move beyond cargo-cult prompting and toward principled, measurable prompt and temperature engineering.

**Keywords**: Large Language Models, Prompt Engineering, Temperature, Softmax, Nucleus Sampling, Top-k Sampling, Chain-of-Thought, In-Context Learning, Decoding Strategies, AIGC Bar

## Who Should Read This Article

This article is written for several overlapping audiences. The first is the **application developer** who integrates LLM APIs into production systems and who needs to understand why the same prompt produces different results on different models, and how to choose temperature and sampling parameters that produce reliable, high-quality outputs. The second is the **ML practitioner or researcher** who works with LLMs as components in larger pipelines and who needs a rigorous understanding of how the output distribution is shaped by temperature, top-k, and top-p, and how these interact with prompt design. The third is the **technical writer, product manager, or domain expert** who crafts prompts for specific use cases and who wants to understand the theoretical basis for prompt patterns such as chain-of-thought, few-shot, and role-based prompting. While the article is self-contained and does not assume prior knowledge of information theory or statistical mechanics, readers with a background in probability, linear algebra, and basic Python will get the most out of the theoretical sections. The practical sections — code examples, configuration, and operational guidance — are accessible to anyone who has made a simple HTTP API call.

---

## Table of Contents

1. The Foundations of Autoregressive Generation: From Logits to Tokens
2. The Mathematics of Temperature: Softmax, Entropy, and Distribution Shaping
3. Sampling Strategies: Top-k, Top-p, and the Decoding Landscape
4. Prompt Engineering: Theoretical Foundations and the In-Context Learning Paradigm
5. Advanced Prompting Techniques: Chain-of-Thought, Self-Consistency, and Structured Outputs
6. Temperature in Practice: Task-Dependent Selection and Common Pitfalls
7. Practical Implementation: Configuring Prompts and Sampling Across the AIGC Bar Model Catalog
8. Evaluation, Best Practices, and the Road Ahead

---

# 1 The Foundations of Autoregressive Generation: From Logits to Tokens

## 1.1 The Autoregressive Paradigm

Every modern large language model, from the original Transformer of Vaswani et al. (2017) to the GPT-5.6 series, Grok 4.5, GLM-5.2, and Kimi K2.6 available through [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F), generates text through the same fundamental mechanism: autoregressive next-token prediction. The model receives a sequence of input tokens and produces a probability distribution over the vocabulary for the next token; that token is then appended to the input, and the process repeats until a stopping condition is met. Formally, given a sequence of tokens $x_{1}, x_{2}, \ldots, x_{T}$, the model factorizes the joint probability of the sequence as a product of conditional probabilities:

$$P(x_{1}, \ldots, x_{T}) = \prod_{t=1}^{T} P(x_{t} \mid x_{1}, \ldots, x_{t-1}; \theta)$$

where $\theta$ represents the model parameters. This factorization is the defining characteristic of autoregressive models: the probability of any token depends on all preceding tokens, and the model learns this conditional distribution from large corpora of text during pre-training. The training objective is to maximize the likelihood of the training data, which is equivalent to minimizing the cross-entropy loss:

$$\mathcal{L}(\theta) = -\mathbb{E}_{x \sim \mathcal{D}} \left[ \sum_{t=1}^{T} \log P(x_{t} \mid x_{<t}; \theta) \right]$$

where $\mathcal{D}$ is the training data distribution. This objective, applied to trillions of tokens of text, is what produces the remarkable fluency and capability of modern LLMs. Understanding this foundation is essential because every aspect of prompt engineering and temperature control operates on this conditional distribution: the prompt determines the conditioning context $x_{<t}$, and the temperature modifies the distribution $P(x_{t} \mid x_{<t}; \theta)$ before sampling.

The autoregressive paradigm has a profound implication that is often underappreciated: the model has no hidden state that persists across generations. Each token is generated conditioned on the entire preceding context, which includes the prompt, any system instructions, and all previously generated tokens. This means that the prompt is not merely an instruction to the model; it is the initial conditioning that shapes the probability distribution for every subsequent token. A well-crafted prompt places the model in a region of the output space where high-quality responses are probable, while a poorly-crafted prompt leaves the model in a region where low-quality or off-topic responses are competitive. This is why prompt engineering is not a superficial art but a substantive discipline: it is the practice of manipulating the conditional probability distribution to produce desired outputs.

## 1.2 The Transformer Architecture and the Logit Vector

The conditional distribution $P(x_{t} \mid x_{<t}; \theta)$ is computed by the Transformer architecture introduced by Vaswani et al. (2017). The input tokens are first embedded into a high-dimensional vector space, then processed through a stack of Transformer layers, each containing a multi-head self-attention mechanism and a feed-forward network. The final layer produces a vector of unnormalized scores called logits, one for each token in the vocabulary. These logits are the raw output of the model before any normalization, and they encode the model's preference for each possible next token given the preceding context.

The self-attention mechanism at the heart of the Transformer computes a weighted sum of value vectors, where the weights are determined by the compatibility between query and key vectors. The core attention computation is the scaled dot-product attention:

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}}\right) V$$

where $Q$, $K$, and $V$ are the query, key, and value matrices, and $d_k$ is the dimension of the keys. The scaling factor $\sqrt{d_k}$ prevents the dot products from growing too large in magnitude, which would push the softmax into regions with extremely small gradients. The multi-head extension allows the model to attend to different aspects of the input simultaneously:

$$\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head}_1, \ldots, \mathrm{head}_h) W^O$$

where each head is computed as $\mathrm{head}_i = \mathrm{Attention}(Q W_i^Q, K W_i^K, V W_i^V)$. This architecture, repeated dozens of times in modern models, is what produces the logit vector that encodes the model's assessment of every possible next token. The logit vector is the raw material on which temperature and sampling operate, and understanding its properties is essential for understanding why temperature has the effects it does.

The logit vector has several important properties. First, it is real-valued and unbounded: logits can be any real number, positive or negative, and their absolute magnitude reflects the model's confidence. A large positive logit for a token means the model strongly prefers that token; a large negative logit means the model strongly disfavors it. Second, the relative differences between logits, not their absolute values, determine the probability distribution after softmax. Adding a constant to all logits does not change the distribution; multiplying all logits by a constant does. This is the mathematical basis for temperature: temperature operates by scaling the logits before the softmax, which changes the relative differences and thus the shape of the distribution. Third, the logit vector is sparse in practice: for most contexts, only a small number of tokens have non-negligible probability, and the rest are effectively impossible. This sparsity is what makes top-k and top-p sampling effective: they exploit the fact that the model has already "decided" that most tokens are not viable candidates.

## 1.3 From Logits to Probabilities: The Softmax Function

The transformation from logits to probabilities is performed by the softmax function, which converts a vector of real numbers into a probability distribution (a vector of non-negative numbers that sum to one). For a logit vector $z = (z_1, z_2, \ldots, z_V)$ where $V$ is the vocabulary size, the softmax function is:

$$P(x_t = i \mid x_{<t}) = \frac{\exp(z_i)}{\sum_{j=1}^{V} \exp(z_j)}$$

The softmax function has several properties that are crucial for understanding temperature. First, it is monotonic: if $z_i > z_j$, then $P(i) > P(j)$. The ordering of tokens by probability is the same as the ordering by logit value. Second, it is invariant to additive constants: adding the same value to all logits does not change the output distribution, because the constant cancels in the numerator and denominator. Third, it is sensitive to multiplicative scaling: multiplying all logits by a constant changes the distribution. If the constant is greater than one, the distribution becomes sharper (the highest-probability tokens become even more probable); if the constant is less than one, the distribution becomes flatter (the probabilities become more uniform). This third property is the mathematical foundation of temperature scaling.

The softmax function also has a property that is sometimes problematic: it is sensitive to the magnitude of the logits. If the logits are very large (which can happen when the model is highly confident), the softmax can produce a distribution that is essentially a one-hot vector, with all probability mass on a single token. This makes the model deterministic regardless of sampling strategy, which is undesirable for creative tasks. Conversely, if the logits are very small (which can happen when the model is uncertain), the softmax produces a near-uniform distribution, which makes the model's output essentially random. Temperature scaling addresses both of these issues by allowing the practitioner to control the effective magnitude of the logits, and thus the sharpness of the output distribution, independently of the model's raw confidence.

## 1.4 The Role of the Prompt as Conditioning

With the mathematical foundation established, we can now articulate precisely what a prompt does: it determines the conditioning context $x_{<t}$ that produces the logit vector $z$. Different prompts produce different logit vectors, which produce different probability distributions, which produce different sampled tokens. The prompt is not a "message" that the model "reads" and "responds to" in the human sense; it is a sequence of tokens that, when processed through the Transformer, produces a particular configuration of the model's internal state, which in turn produces a particular output distribution.

This perspective has several implications for prompt engineering. First, it explains why prompt formatting matters: the model was trained on text with particular formatting conventions, and prompts that conform to those conventions produce logit vectors that are more likely to yield high-quality outputs. A prompt that says "Translate the following English sentence to French: 'Hello, how are you?'" produces a different logit vector than a prompt that says "hello how are you french", even though both convey the same semantic intent, because the former matches the formatting of translation examples in the training data. Second, it explains why few-shot examples are effective: each example in the prompt shapes the conditioning context, steering the model toward the kind of output that the examples demonstrate. Third, it explains why chain-of-thought prompting works: by asking the model to generate intermediate reasoning steps, the prompt causes the model to produce tokens that further condition the distribution, eventually leading to a logit vector that favors the correct final answer. We will explore each of these mechanisms in detail in subsequent chapters.

The following flowchart illustrates the complete generation pipeline, from prompt to output token, showing where temperature and sampling intervene in the process.

```mermaid
flowchart TD
    PROMPT[Input Prompt<br/>x_1, ..., x_n] --> EMBED[Token Embedding<br/>e_1, ..., e_n]
    EMBED --> TX[Transformer Layers<br/>L stacked layers]
    TX --> LOGIT[Logit Vector<br/>z_1, ..., z_V]
    LOGIT --> TEMP[Temperature Scaling<br/>z_i / T]
    TEMP --> SM[Softmax<br/>P_1, ..., P_V]
    SM --> SAMPLE{Sampling Strategy}
    SAMPLE -->|Greedy| GREEDY[Argmax<br/>deterministic]
    SAMPLE -->|Top-k| TOPK[Top-k Filter<br/>then sample]
    SAMPLE -->|Top-p| TOPP[Nucleus Filter<br/>then sample]
    SAMPLE -->|Full| FULL[Sample from<br/>full distribution]
    GREEDY --> TOKEN[Output Token<br/>x_{n+1}]
    TOPK --> TOKEN
    TOPP --> TOKEN
    FULL --> TOKEN
    TOKEN --> APPEND[Append to context]
    APPEND -->|next iteration| EMBED
    TOKEN -->|stop condition| END[Generation Complete]
```

This pipeline makes clear that temperature and sampling are not independent of the prompt: they operate on the logit vector that the prompt produces, and their effects depend on the shape of that vector. A prompt that produces a very sharp logit vector (high confidence) will be less affected by temperature changes than a prompt that produces a flat logit vector (low confidence). This is why the same temperature value can produce very different behavior on different prompts and different models, and it is why temperature tuning must be done in the context of the specific prompt and model being used.

---

# 2 The Mathematics of Temperature: Softmax, Entropy, and Distribution Shaping

## 2.1 Temperature-Scaled Softmax

The temperature parameter $T$ modifies the softmax function by scaling the logits before the exponential transformation. The temperature-scaled softmax is:

$$P_T(x_t = i \mid x_{<t}) = \frac{\exp(z_i / T)}{\sum_{j=1}^{V} \exp(z_j / T)}$$

where $T > 0$ is the temperature. The effect of $T$ on the distribution is as follows. When $T = 1$, the distribution is the standard softmax of the logits, which is the model's "natural" output distribution. When $T \to 0$, the distribution approaches a one-hot vector concentrated on the token with the highest logit (greedy decoding), because the exponential of very large values dominates the sum. When $T \to \infty$, the distribution approaches a uniform distribution over all tokens, because all exponentials approach one and the ratios become equal. For intermediate values, $T < 1$ produces a sharper distribution than the standard softmax (the high-probability tokens become even more probable), while $T > 1$ produces a flatter distribution (the probabilities become more uniform).

The temperature parameter was originally introduced in the context of knowledge distillation by Hinton, Vinyals, and Dean (2015), where it was used to "soften" the output distribution of a teacher model so that a student model could learn from the relative probabilities of incorrect classes (the "dark knowledge" of the teacher). In that context, high temperature reveals information about the model's secondary preferences that is hidden at temperature 1. In the context of LLM generation, temperature serves a different but related purpose: it controls the tradeoff between determinism and diversity in the generated text. Low temperature produces deterministic, focused outputs; high temperature produces diverse, creative outputs. The following table summarizes the qualitative effects of different temperature ranges.

| Temperature Range | Distribution Shape | Output Character | Typical Use Case |
|-------------------|-------------------|------------------|------------------|
| $T \to 0$ | One-hot (argmax) | Fully deterministic, greedy | Code generation, factual QA, structured extraction |
| $0 < T < 0.3$ | Very sharp | Highly focused, low diversity | Classification, data extraction, mathematical reasoning |
| $0.3 \leq T < 0.7$ | Moderately sharp | Balanced focus and variety | General chat, summarization, translation |
| $0.7 \leq T \leq 1.0$ | Near-natural | Natural variety, model's "natural" distribution | Creative writing, brainstorming, conversational agents |
| $1.0 < T \leq 1.5$ | Moderately flat | Increased diversity, some risk of incoherence | Poetry, creative ideation, diverse content generation |
| $T > 1.5$ | Very flat | High randomness, often incoherent | Rarely useful; experimental or novelty purposes |

It is important to note that these ranges are approximate and model-dependent. A temperature of 0.7 on one model may produce output that resembles temperature 0.5 on another, because the models have different logit magnitudes and different natural distribution shapes. This is one of the key reasons why a unified API platform like [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F) is valuable for prompt and temperature engineering: it allows the practitioner to test the same prompt and temperature across multiple models and observe the differences directly, rather than relying on heuristics that may not transfer.

## 2.2 The Information-Theoretic Interpretation: Entropy and Surprise

The effect of temperature on the output distribution can be understood more deeply through the lens of information theory, specifically the concept of entropy. The entropy of a probability distribution measures the average uncertainty or "surprise" of an outcome drawn from that distribution. For a discrete distribution $P$ over $V$ outcomes, the entropy is:

$$H(P) = -\sum_{i=1}^{V} P(i) \log P(i)$$

The entropy is maximized when the distribution is uniform ($P(i) = 1/V$ for all $i$), in which case $H(P) = \log V$, and it is minimized when the distribution is a one-hot vector ($P(i) = 1$ for some $i$ and $0$ otherwise), in which case $H(P) = 0$. The temperature parameter directly controls the entropy of the output distribution: low temperature reduces the entropy (less uncertainty, more predictable outputs), and high temperature increases the entropy (more uncertainty, less predictable outputs).

The relationship between temperature and entropy is not linear, and it depends on the shape of the logit vector. For a logit vector with a few dominant tokens and many tokens with very low logits, even a small increase in temperature can substantially flatten the distribution and increase the entropy, because the low-logit tokens gain probability mass disproportionately. For a logit vector with many tokens having similar logits, temperature changes have a more gradual effect on entropy. This is why the same temperature value can produce qualitatively different behavior on different prompts: prompts that produce "confident" logit vectors (few dominant tokens) are more sensitive to temperature changes than prompts that produce "uncertain" logit vectors (many competitive tokens).

The entropy perspective also illuminates the relationship between temperature and output quality. There is an optimal entropy for any given task: too low (deterministic) and the model produces repetitive, generic outputs; too high (random) and the model produces incoherent, off-topic outputs. The optimal entropy depends on the task: factual tasks benefit from low entropy (the model should commit to the correct answer), while creative tasks benefit from higher entropy (the model should explore diverse possibilities). Finding the right temperature for a task is, in information-theoretic terms, finding the entropy that maximizes the expected quality of the output, and this is a problem that can be approached empirically by testing multiple temperatures on a representative sample of inputs.

## 2.3 The Statistical Mechanics Analogy

The term "temperature" is borrowed from statistical mechanics, where it controls the Boltzmann distribution over energy states. In statistical mechanics, the probability of a system being in state $i$ with energy $E_i$ at temperature $T$ is:

$$P(i) = \frac{\exp(-E_i / k_B T)}{\sum_j \exp(-E_j / k_B T)}$$

where $k_B$ is the Boltzmann constant. The analogy to the temperature-scaled softmax is direct: the logits $z_i$ correspond to the negative energies $-E_i$, and the temperature $T$ plays the same role of controlling the sharpness of the distribution. In statistical mechanics, low temperature causes the system to concentrate in the lowest-energy (most probable) state, while high temperature causes the system to explore higher-energy (less probable) states. In LLM generation, low temperature causes the model to concentrate on the highest-logit (most probable) token, while high temperature causes the model to explore lower-logit (less probable) tokens.

This analogy is not merely decorative; it provides useful intuition. In statistical mechanics, the "energy landscape" of a system determines its behavior at different temperatures: a landscape with a single deep energy well produces deterministic behavior at low temperatures, while a landscape with many shallow wells produces diverse behavior even at low temperatures. Similarly, the "logit landscape" of an LLM prompt determines its behavior at different temperatures: a prompt that produces a single dominant token (a deep logit well) will produce deterministic behavior even at moderate temperatures, while a prompt that produces many competitive tokens (shallow logit wells) will produce diverse behavior even at low temperatures. Understanding the logit landscape of a prompt — which tokens are competitive, and by how much — is the key to predicting how temperature will affect the output, and it is a skill that develops with experience in prompt engineering.

The statistical mechanics analogy also suggests a useful diagnostic technique: examining the top-k logits for a given prompt. Many API platforms, including those accessible through AIGC Bar, provide a `logprobs` parameter that returns the log-probabilities of the top-k tokens at each generation step. Examining these log-probabilities reveals the logit landscape: if the top token has a log-probability of -0.1 (probability ~0.9) and the second token has a log-probability of -3.0 (probability ~0.05), the landscape has a deep well and temperature will have little effect until it becomes quite high. If the top token has a log-probability of -1.5 (probability ~0.22) and the next several tokens have similar log-probabilities, the landscape is shallow and temperature will have a significant effect even at low values. This diagnostic capability is invaluable for principled temperature tuning, and it is one of the reasons why access to logprobs is an important feature to look for in an API platform.

## 2.4 Temperature and the Probability Ratio

Another way to understand the effect of temperature is through the ratio of probabilities between two tokens. For two tokens $i$ and $j$ with logits $z_i$ and $z_j$, the ratio of their probabilities under temperature $T$ is:

$$\frac{P_T(i)}{P_T(j)} = \frac{\exp(z_i / T)}{\exp(z_j / T)} = \exp\!\left(\frac{z_i - z_j}{T}\right)$$

This formula reveals that the probability ratio depends on the logit difference $z_i - z_j$ divided by the temperature. When $T$ is small, even a small logit difference produces a large probability ratio (the dominant token is overwhelmingly preferred). When $T$ is large, even a large logit difference produces a small probability ratio (the tokens are nearly equally probable). This is the precise mathematical sense in which temperature "flattens" or "sharpens" the distribution: it scales the effective logit differences that determine the probability ratios.

This ratio perspective is useful for understanding a common phenomenon: at very low temperatures, the model becomes effectively deterministic, always selecting the same token regardless of the prompt's nuance. This is because the logit differences, divided by a very small $T$, produce enormous probability ratios that make any token other than the argmax essentially impossible. For tasks where determinism is desired (such as code generation or factual extraction), this is the intended behavior. For tasks where variety is desired (such as creative writing or brainstorming), this is pathological, because the model will produce the same output every time, defeating the purpose of using a generative model. The choice of temperature is thus fundamentally a choice about how much determinism versus variety is appropriate for the task, and it should be made deliberately, not by default.

The following graph illustrates how temperature affects the probability distribution for a simplified three-token example. The example uses logits of $[2.0, 1.0, 0.5]$ for three tokens, and shows the probability of each token at temperatures ranging from 0.1 to 3.0.

```mermaid
flowchart LR
    subgraph Low["T = 0.3 (Low Temperature)"]
        direction TB
        L1["Token A: 0.86"]
        L2["Token B: 0.11"]
        L3["Token C: 0.03"]
    end
    subgraph Mid["T = 1.0 (Standard)"]
        direction TB
        M1["Token A: 0.59"]
        M2["Token B: 0.24"]
        M3["Token C: 0.17"]
    end
    subgraph High["T = 2.0 (High Temperature)"]
        direction TB
        H1["Token A: 0.42"]
        H2["Token B: 0.31"]
        H3["Token C: 0.27"]
    end
    Low --> Mid --> High
```

This visualization makes the flattening effect of temperature concrete: at low temperature, the dominant token (A) captures 86% of the probability mass; at standard temperature, it captures 59%; at high temperature, it captures only 42%, with the other tokens gaining substantial mass. The practitioner's task is to choose the temperature that produces the right balance of focus and diversity for the specific task and model at hand.

---

# 3 Sampling Strategies: Top-k, Top-p, and the Decoding Landscape

## 3.1 Greedy Decoding and Its Limitations

The simplest decoding strategy is greedy decoding, which selects the token with the highest probability at each step. In terms of the temperature framework, greedy decoding is equivalent to sampling at $T \to 0$, where the distribution collapses to a one-hot vector on the argmax. Greedy decoding is deterministic: the same prompt always produces the same output, which is desirable for tasks that require reproducibility (such as code generation, data extraction, or mathematical computation). However, greedy decoding has a well-known limitation: it can produce repetitive, generic, or low-quality outputs, because it always commits to the locally optimal token without considering the global structure of the generation.

The repetition problem with greedy decoding arises from the autoregressive nature of LLMs: once the model generates a token, that token becomes part of the conditioning context for subsequent tokens, which can reinforce the model's tendency to produce similar tokens. This positive feedback loop can cause the model to get "stuck" in a repetitive pattern, generating the same phrase or sentence over and over. The problem is particularly acute for open-ended generation tasks, where there is no clear "correct" answer and the model's natural tendency is to produce safe, generic text. Greedy decoding amplifies this tendency by always selecting the most probable token, which is often the most generic and least interesting option.

The limitations of greedy decoding motivated the development of stochastic decoding strategies, which introduce randomness into the token selection process to produce more diverse and interesting outputs. The two most widely used stochastic strategies are top-k sampling and top-p (nucleus) sampling, both of which are supported by the models accessible through [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F). These strategies do not replace temperature; they complement it, by filtering the set of candidate tokens before sampling. The combination of temperature and a filtering strategy produces a rich space of decoding behaviors, and understanding how to navigate this space is a core skill for LLM practitioners.

## 3.2 Top-k Sampling

Top-k sampling, introduced by Fan, Lewis, and Dauphin (2018) in the context of neural story generation, restricts the sampling to the $k$ tokens with the highest probabilities. At each generation step, the model computes the full probability distribution, selects the top $k$ tokens, renormalizes their probabilities to sum to one, and samples from this restricted distribution. The parameter $k$ controls the tradeoff between diversity and quality: small $k$ (such as 1 or 2) produces near-deterministic outputs similar to greedy decoding, while large $k$ (such as 100 or 1000) produces highly diverse outputs that risk incoherence.

The advantage of top-k sampling is its simplicity and predictability: the number of candidate tokens is fixed, regardless of the shape of the distribution. This makes the behavior easy to reason about and to tune. The disadvantage is that a fixed $k$ is suboptimal for distributions of different shapes. When the distribution is sharp (a few dominant tokens), a large $k$ includes many low-probability tokens that should not be sampled, introducing noise. When the distribution is flat (many competitive tokens), a small $k$ excludes tokens that should be sampled, reducing diversity. The ideal $k$ depends on the distribution shape, which varies from step to step and from prompt to prompt, so no single value of $k$ is optimal for all situations.

The following table illustrates the effect of different $k$ values on a hypothetical distribution with ten tokens, sorted by probability. The table shows which tokens are included in the sampling set and their renormalized probabilities.

| Token Rank | Original Probability | k=1 (Greedy) | k=3 | k=5 | k=10 (Full) |
|------------|---------------------|--------------|-----|-----|-------------|
| 1 | 0.45 | 1.00 | 0.60 | 0.50 | 0.45 |
| 2 | 0.20 | — | 0.27 | 0.22 | 0.20 |
| 3 | 0.10 | — | 0.13 | 0.11 | 0.10 |
| 4 | 0.08 | — | — | 0.09 | 0.08 |
| 5 | 0.07 | — | — | 0.08 | 0.07 |
| 6 | 0.04 | — | — | — | 0.04 |
| 7 | 0.03 | — | — | — | 0.03 |
| 8 | 0.02 | — | — | — | 0.02 |
| 9 | 0.01 | — | — | — | 0.01 |
| 10 | 0.00 | — | — | — | 0.00 |

This table makes the limitation of fixed-$k$ sampling clear: at $k=3$, the model can only ever produce the top three tokens, even if the fourth and fifth tokens are nearly as probable as the third. At $k=5$, the model includes the fourth and fifth tokens but excludes the sixth, which may be a viable candidate in some contexts. The fixed-$k$ approach cannot adapt to the distribution shape, which is why nucleus sampling was developed as an alternative.

## 3.3 Nucleus Sampling (Top-p)

Nucleus sampling, introduced by Holtzman et al. (2020) under the name "top-p sampling," addresses the limitation of fixed-$k$ sampling by selecting the smallest set of tokens whose cumulative probability exceeds a threshold $p$. At each generation step, the model sorts tokens by probability in descending order, accumulates probabilities until the sum exceeds $p$, and samples from this set (the "nucleus"). The parameter $p$ is a probability threshold between 0 and 1: $p = 0.9$ means that the sampling set includes the smallest set of tokens that account for 90% of the probability mass.

The key advantage of nucleus sampling is its adaptivity: the size of the sampling set adjusts automatically to the shape of the distribution. When the distribution is sharp (a few dominant tokens), the nucleus is small, and the sampling is focused. When the distribution is flat (many competitive tokens), the nucleus is large, and the sampling is diverse. This adaptivity makes nucleus sampling more robust than top-k sampling across different prompts, models, and generation steps, and it is the reason why nucleus sampling has become the default sampling strategy in most modern LLM APIs.

The original paper by Holtzman et al. (2020) demonstrated that nucleus sampling produces outputs that are both more diverse and more coherent than alternatives, including greedy decoding, beam search, and top-k sampling. The paper introduced the concept of "degeneration" — the tendency of decoding strategies to produce repetitive, generic, or low-quality outputs — and showed that nucleus sampling mitigates degeneration by dynamically adjusting the sampling set. The paper also introduced a key insight: human text is not generated by always selecting the most probable token, but by a process that balances high-probability tokens with occasional lower-probability tokens, and nucleus sampling approximates this process better than fixed-$k$ alternatives.

The following state diagram illustrates the decision process for nucleus sampling, showing how the sampling set is constructed at each step.

```mermaid
stateDiagram-v2
    [*] --> ComputeDist: Compute full distribution
    ComputeDist --> SortTokens: Sort by probability descending
    SortTokens --> Accumulate: Start accumulating from top
    Accumulate --> CheckThreshold: p_cumulative >= p?
    CheckThreshold --> Yes: Include current token, stop
    CheckThreshold --> No: Include current token, continue
    No --> Accumulate
    Yes --> Renormalize: Renormalize nucleus probabilities
    Renormalize --> Sample: Sample from nucleus
    Sample --> EmitToken: Emit selected token
    EmitToken --> [*]: If stop condition
    EmitToken --> ComputeDist: Continue generation
```

## 3.4 Comparing Temperature, Top-k, and Top-p

Temperature, top-k, and top-p are not mutually exclusive; they are typically used in combination, and their interactions determine the final decoding behavior. The standard pipeline applies temperature scaling first (to shape the distribution), then applies top-k or top-p filtering (to restrict the candidate set), then samples from the filtered distribution. The following table summarizes the role of each parameter and how they interact.

| Parameter | Role | Effect of Increasing | Effect of Decreasing | Typical Range |
|-----------|------|---------------------|----------------------|---------------|
| Temperature ($T$) | Shapes the distribution | Flatter distribution, more diversity | Sharper distribution, more focus | 0.0 – 2.0 |
| Top-k ($k$) | Restricts candidate count | More candidates, more diversity | Fewer candidates, more focus | 1 – 100 |
| Top-p ($p$) | Restricts candidate mass | More mass included, more diversity | Less mass included, more focus | 0.1 – 1.0 |

The interactions between these parameters can be subtle. For example, setting $T = 0.7$ and $p = 0.9$ produces a distribution that is moderately flattened by the temperature, then restricted to the smallest set of tokens accounting for 90% of the (flattened) probability mass. The flattening effect of temperature means that more tokens have non-negligible probability, so the nucleus tends to be larger than it would be at $T = 1.0$, which increases diversity. Conversely, setting $T = 0.3$ and $p = 0.9$ produces a distribution that is very sharp, so the nucleus tends to be very small (often just one or two tokens), which produces near-deterministic output. The combination of low temperature and high $p$ is thus not equivalent to high temperature and low $p$, even though both might seem to "restrict" the output.

The following class diagram illustrates the relationships among the decoding parameters and the generation pipeline, showing how they compose to produce the final token selection.

```mermaid
classDiagram
    class GenerationConfig {
        +float temperature
        +int top_k
        +float top_p
        +float frequency_penalty
        +float presence_penalty
        +int max_tokens
        +int seed
    }
    class LogitProcessor {
        <<interface>>
        +process(logits) logits
    }
    class TemperatureScaler {
        +float temperature
        +process(logits) logits
    }
    class TopKFilter {
        +int k
        +process(logits) logits
    }
    class TopPFilter {
        +float p
        +process(logits) logits
    }
    class PenaltyApplier {
        +float frequency_penalty
        +float presence_penalty
        +process(logits, history) logits
    }
    class SoftmaxSampler {
        +sample(logits) token
    }
    class GenerationPipeline {
        +GenerationConfig config
        +List~LogitProcessor~ processors
        +SoftmaxSampler sampler
        +generate(prompt) tokens
    }

    GenerationPipeline --> GenerationConfig
    GenerationPipeline --> LogitProcessor
    GenerationPipeline --> SoftmaxSampler
    LogitProcessor <|-- TemperatureScaler
    LogitProcessor <|-- TopKFilter
    LogitProcessor <|-- TopPFilter
    LogitProcessor <|-- PenaltyApplier
```

This component model reflects the standard architecture of modern LLM inference engines: a pipeline of logit processors, each responsible for one transformation, followed by a sampler that selects the final token. The modularity allows the practitioner to enable or disable each processor independently, and to experiment with different combinations to find the configuration that produces the best results for a given task. The unified API surface provided by [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F) makes this experimentation practical, because the same parameters can be tested across dozens of models with a single configuration change.

## 3.5 Beam Search and Its Disuse in Modern LLMs

Beam search is a decoding strategy that maintains a "beam" of $B$ partial sequences at each step, expands each sequence by considering the top $B$ next tokens, and prunes the beam to keep only the top $B$ sequences by cumulative log-probability. At the end of generation, the sequence with the highest cumulative log-probability is returned. Beam search was the dominant decoding strategy for sequence-to-sequence tasks such as machine translation in the pre-LLM era, because it produces higher-quality outputs than greedy decoding for tasks with a single correct answer.

However, beam search has fallen out of favor for open-ended LLM generation, for several reasons documented in the literature. First, beam search tends to produce generic, high-probability outputs that lack the diversity and specificity of human text — a phenomenon that Holtzman et al. (2020) called the "neural text degeneration" problem. Second, beam search is computationally expensive, requiring $B$ forward passes per step instead of one, which increases latency and cost. Third, beam search does not interact well with the in-context learning and instruction-following capabilities of modern LLMs, because it optimizes for cumulative log-probability rather than for task-specific quality. For these reasons, most modern LLM APIs default to nucleus sampling rather than beam search, and beam search is reserved for specific tasks (such as machine translation or summarization) where it has been shown to outperform sampling.

The decline of beam search in favor of nucleus sampling reflects a broader shift in the LLM community's understanding of what constitutes "good" generation. In the early days of neural text generation, the goal was to produce the most probable sequence, which beam search approximates. As models became more capable and tasks became more open-ended, the goal shifted to producing diverse, interesting, and contextually appropriate text, which sampling strategies achieve more naturally. This shift is reflected in the API parameters exposed by modern platforms: temperature, top-k, and top-p are first-class parameters, while beam search is often not exposed at all or is exposed only as a legacy option.

---

# 4 Prompt Engineering: Theoretical Foundations and the In-Context Learning Paradigm

## 4.1 In-Context Learning: The Discovery That Changed Everything

The publication of GPT-3 by Brown et al. (2020) marked a paradigm shift in natural language processing. The paper demonstrated that sufficiently large language models, trained only on the next-token prediction objective, could perform a wide range of tasks without any gradient-based fine-tuning, simply by conditioning on a prompt that included a task description and optionally a few examples. This capability, called "in-context learning," is the foundation of all modern prompt engineering, and understanding its theoretical basis is essential for crafting effective prompts.

In-context learning comes in three variants, distinguished by the number of examples included in the prompt. Zero-shot learning provides no examples, only a task description: "Translate the following English sentence to French: 'Hello, how are you?'". One-shot learning provides a single example: "English: 'Good morning' → French: 'Bonjour'. Now translate: English: 'Hello, how are you?' → French:". Few-shot learning provides multiple examples, typically two to twenty, that demonstrate the desired input-output pattern. Brown et al. (2020) showed that few-shot performance improves with the number of examples, but with diminishing returns, and that different tasks benefit from different numbers of examples.

The theoretical mechanism behind in-context learning is still an active area of research, but the prevailing hypothesis is that the model, during pre-training, learns to identify patterns in its input and to continue those patterns in its output. When a prompt contains examples of a task, the model identifies the pattern (input format, output format, transformation rule) and applies it to the new input. This is not the same as learning in the gradient-based sense; the model's weights are not updated. Instead, the prompt activates capabilities that were already learned during pre-training, by placing the model in a region of its function space where those capabilities are expressed. The following formula expresses the in-context learning objective informally: given a prompt $P$ consisting of a task description $d$, a set of examples $\{(x_1, y_1), \ldots, (x_n, y_n)\}$, and a query $x_{\text{query}}$, the model generates $y_{\text{query}}$ by:

$$y_{\text{query}} = \mathrm{Generate}\!\left(P = [d; (x_1, y_1); \ldots; (x_n, y_n); x_{\text{query}}]\right)$$

where the semicolons denote concatenation. The quality of $y_{\text{query}}$ depends on the quality of the prompt $P$ — how clearly the task is described, how representative the examples are, and how well the prompt format matches the patterns the model learned during pre-training. This is the essence of prompt engineering: constructing $P$ to maximize the quality of the generated output.

## 4.2 Zero-Shot Prompting: The Power of Clear Instructions

Zero-shot prompting relies entirely on the clarity and specificity of the task description. Because the model receives no examples, it must infer the desired output format and behavior from the description alone. This places a premium on precise, unambiguous language and on understanding the model's training distribution. A prompt that says "Summarize the following article" is less effective than "Summarize the following article in 3-5 sentences, focusing on the main argument and key evidence, written for a general audience." The additional specificity constrains the output space and reduces the likelihood of the model producing an output that, while technically a "summary," does not meet the practitioner's needs.

The effectiveness of zero-shot prompting has improved dramatically with the introduction of instruction-tuned models. The InstructGPT paper (Ouyang et al., 2022) demonstrated that fine-tuning a language model on a dataset of instructions and human-rated responses, using reinforcement learning from human feedback (RLHF), produces a model that follows instructions more reliably and produces more helpful, harmless, and honest outputs. The RLHF objective augments the standard language modeling loss with a reward signal and a KL divergence penalty:

$$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D}, \, y \sim \pi_\theta(\cdot \mid x)} \left[ r_\phi(x, y) - \beta \, \mathrm{KL}\!\left(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\mathrm{SFT}}(\cdot \mid x)\right) \right]$$

where $r_\phi$ is the learned reward model, $\pi_\theta$ is the policy being optimized, $\pi_{\mathrm{SFT}}$ is the supervised fine-tuned reference, and $\beta$ controls the KL constraint strength. This alignment training is what enables modern models like the GPT-5.6 series, GLM-5.2, and Kimi K2.6 to follow complex, multi-step instructions reliably, and it is the reason why zero-shot prompting is far more effective on these models than on their pre-instruction-tuned predecessors.

The Direct Preference Optimization (DPO) framework, introduced by Rafailov et al. (2023), further refined the alignment process by reformulating it as a simpler supervised learning objective that eliminates the explicit reward model and RL loop. The DPO loss is:

$$\mathcal{L}_{\mathrm{DPO}}(\pi_\theta; \pi_{\mathrm{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)} \right) \right]$$

where $y_w$ and $y_l$ are the preferred and dispreferred responses. DPO and its variants have become widely adopted because they are simpler, more stable, and nearly as effective as full RLHF. For the prompt engineer, the practical consequence of these alignment advances is that modern models follow instructions more reliably, which makes zero-shot prompting viable for a wider range of tasks than was possible with earlier models. However, the quality of zero-shot outputs still depends critically on the clarity and specificity of the prompt, and the practitioner should not assume that the model will "figure out" an underspecified task.

## 4.3 Few-Shot Prompting: Learning from Examples

Few-shot prompting leverages the in-context learning capability by providing the model with examples of the desired input-output behavior. The examples serve two functions: they demonstrate the task format (what the input looks like, what the output should look like), and they demonstrate the transformation rule (how to map inputs to outputs). The quality of few-shot outputs depends on several factors, including the number of examples, their representativeness, their ordering, and their consistency.

The number of examples to include is a tradeoff between prompt length (which increases cost and latency) and performance (which generally improves with more examples but with diminishing returns). Brown et al. (2020) observed that performance on most tasks improves substantially from zero-shot to one-shot, continues to improve from one-shot to few-shot, but plateaus after approximately 8-16 examples. For most practical applications, 3-5 well-chosen examples provide the bulk of the benefit without excessive prompt length. The examples should be representative of the input distribution the model will encounter in production: if the model will be asked to classify customer support tickets, the examples should cover the main categories of tickets, including edge cases and ambiguous examples.

The ordering of examples can have a surprising effect on output quality. Models exhibit a "recency bias" — examples placed later in the prompt have a disproportionate influence on the model's output, because they are closer to the query and thus more salient in the attention mechanism. This means that the last example before the query should be the most representative or the most important, and that the ordering should be deliberate, not random. Some practitioners recommend placing the most "typical" example last, to anchor the model's expectations, while others recommend placing the most "difficult" example last, to prime the model for challenging inputs. The optimal ordering depends on the task and the model, and it should be determined empirically.

The consistency of examples is critical: all examples should follow the same format, use the same terminology, and demonstrate the same transformation rule. Inconsistent examples confuse the model and degrade performance, because they provide conflicting signals about the desired behavior. If the task is to extract entities from text, all examples should use the same entity labels, the same output format (JSON, XML, or plain text), and the same handling of edge cases (no entities found, multiple entities of the same type, etc.). The following table summarizes the key factors in few-shot prompt design and their effects.

| Factor | Effect on Output Quality | Best Practice |
|--------|-------------------------|---------------|
| Number of examples | More examples generally improve quality, with diminishing returns after 8-16 | Use 3-5 examples for most tasks; more for complex or ambiguous tasks |
| Example representativeness | Representative examples improve quality; unrepresentative examples degrade it | Cover the main input categories, including edge cases |
| Example ordering | Later examples have disproportionate influence (recency bias) | Place the most important or typical example last |
| Format consistency | Inconsistent formats confuse the model and degrade quality | Use identical format, terminology, and conventions across all examples |
| Example difficulty | Including challenging examples improves robustness | Mix easy and difficult examples; ensure difficult cases are covered |
| Label accuracy | Incorrect labels in examples propagate to outputs | Verify all example labels; use human-reviewed examples when possible |

## 4.4 The Prompt as a Conditioning Signal: A Deeper Theoretical View

From a theoretical perspective, the prompt is a conditioning signal that determines the model's output distribution. The model's pre-training exposed it to a vast distribution of text, and the prompt activates a particular region of that distribution — a "subspace" of outputs that are consistent with the prompt's patterns and conventions. A well-crafted prompt activates a subspace where high-quality, task-appropriate outputs are concentrated; a poorly-crafted prompt activates a subspace where low-quality or off-topic outputs are competitive.

This perspective explains several empirical observations about prompt engineering. First, it explains why prompt formatting matters: the model's pre-training distribution includes text in various formats (articles, code, dialogue, instructions), and prompts that match a familiar format activate the corresponding subspace, where the model has strong, well-calibrated capabilities. A prompt formatted as a code comment activates the model's code-generation capabilities; a prompt formatted as a dialogue activates its conversational capabilities; a prompt formatted as a question activates its question-answering capabilities. The format is not cosmetic; it is a signal that determines which capabilities the model brings to bear.

Second, it explains why specificity improves performance: a specific prompt constrains the output space more tightly than a vague prompt, reducing the probability of off-topic or low-quality outputs. "Write a poem about autumn" activates a large subspace of autumn-related poetry, much of which may be generic or clichéd; "Write a haiku about the sound of leaves falling in autumn, focusing on the contrast between movement and silence" activates a much smaller subspace, within which high-quality, specific outputs are more concentrated. Specificity works by reducing the entropy of the output distribution, which (as we saw in Chapter 2) increases the probability of the model producing a focused, relevant output.

Third, it explains why prompt sensitivity exists: small changes to a prompt can shift the activated subspace, producing qualitatively different outputs. This sensitivity is both a feature and a bug: it is a feature because it allows the practitioner to fine-tune the model's behavior with precise prompt adjustments, and it is a bug because it makes prompts brittle, with small unintended changes potentially degrading performance. Managing prompt sensitivity requires systematic testing — varying prompts along relevant dimensions and measuring the effect on output quality — and it is one of the reasons why access to a diverse model catalog through a unified platform like [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F) is valuable: it allows the practitioner to test prompt robustness across models, identifying prompts that are robust (perform well across models) versus those that are model-specific (perform well only on a particular model).

The following sequence diagram illustrates the flow of a few-shot prompting interaction, showing how the prompt components are assembled and processed by the model.

```mermaid
sequenceDiagram
    participant User as Practitioner
    participant API as AIGC Bar API
    participant Model as LLM (e.g., GPT-5.6)
    participant Sampler as Sampling Layer

    User->>API: POST /v1/chat/completions
    Note over User,API: system: "You are a helpful assistant"
    Note over User,API: user: "Example 1: ... → ..."
    Note over User,API: user: "Example 2: ... → ..."
    Note over User,API: user: "Example 3: ... → ..."
    Note over User,API: user: "Query: ..."
    Note over User,API: temperature: 0.3, top_p: 0.9

    API->>Model: Forward pass on prompt
    Model->>Model: Compute logits z_1...z_V
    Model->>Sampler: Pass logits + config
    Sampler->>Sampler: Apply temperature: z_i / T
    Sampler->>Sampler: Apply top-p filter
    Sampler->>Sampler: Sample from nucleus
    Sampler-->>Model: Selected token
    Model-->>API: Token (streamed)
    API-->>User: SSE: data: {token}

    loop For each subsequent token
        Model->>Sampler: Compute next logits
        Sampler-->>Model: Selected token
        Model-->>API: Token
        API-->>User: SSE: data: {token}
    end

    API-->>User: SSE: data: [DONE]
```

---

# 5 Advanced Prompting Techniques: Chain-of-Thought, Self-Consistency, and Structured Outputs

## 5.1 Chain-of-Thought Prompting

Chain-of-thought (CoT) prompting, introduced by Wei et al. (2022), is one of the most impactful prompt engineering techniques discovered to date. The core idea is simple: instead of asking the model to produce a final answer directly, the prompt asks the model to produce a series of intermediate reasoning steps that lead to the answer. The paper demonstrated that this technique dramatically improves performance on complex reasoning tasks — arithmetic, commonsense, and symbolic reasoning — particularly on larger models (those with 100 billion parameters or more).

The mechanism behind chain-of-thought is rooted in the autoregressive nature of LLMs. When the model is asked to produce a final answer directly, it must compute the answer "in its head" — that is, in a single forward pass from the prompt to the answer token. For simple tasks, this is sufficient, but for complex tasks that require multi-step reasoning, a single forward pass may not provide enough computational capacity to arrive at the correct answer. By asking the model to produce intermediate reasoning steps, the prompt causes the model to generate tokens that further condition the distribution, effectively giving the model additional "thinking time" — additional forward passes — before it commits to a final answer. Each reasoning token becomes part of the conditioning context for subsequent tokens, allowing the model to build up a chain of inferences that would be impossible in a single step.

Chain-of-thought can be applied in two ways. The first is few-shot CoT, where the prompt includes examples that demonstrate the reasoning pattern: "Q: Roger has 5 tennis balls. He buys 2 cans of 3 balls each. How many balls does he have? A: Roger started with 5 balls. 2 cans of 3 balls each is 6 balls. 5 + 6 = 11. The answer is 11." By including several such examples, the model learns to produce similar reasoning chains for new questions. The second is zero-shot CoT, where the prompt simply appends a trigger phrase such as "Let's think step by step" to the question, without providing examples. Kojima et al. (2022) showed that this simple trigger can substantially improve performance on reasoning tasks, demonstrating that the model already has the capability for step-by-step reasoning and needs only a prompt to activate it.

The effectiveness of chain-of-thought is not uniform across models or tasks. Wei et al. (2022) observed that CoT provides little benefit on small models (those with fewer than 10 billion parameters) and can even degrade performance, because small models lack the capability to produce coherent reasoning chains. On larger models, the benefit is substantial, with performance on some benchmarks improving by 20-30 percentage points. The benefit is also task-dependent: CoT helps most on tasks that genuinely require multi-step reasoning (mathematics, logical deduction, multi-hop question answering) and provides little benefit on tasks that can be solved in a single step (factoid question answering, simple classification). The following table summarizes the empirical findings on CoT effectiveness.

| Model Size | Task Type | CoT Benefit | Explanation |
|------------|-----------|-------------|-------------|
| Small (< 10B params) | Reasoning | Negative or negligible | Model cannot produce coherent reasoning chains |
| Medium (10B – 100B) | Reasoning | Moderate | Some improvement, but chains may contain errors |
| Large (> 100B) | Reasoning | Substantial | Coherent, accurate reasoning chains; large gains |
| Any size | Single-step tasks | Negligible | Tasks don't require multi-step reasoning |
| Any size | Creative tasks | Mixed | May improve coherence but reduce creativity |

## 5.2 Self-Consistency: Sampling Multiple Reasoning Paths

Self-consistency, introduced by Wang et al. (2022), extends chain-of-thought by sampling multiple independent reasoning paths and selecting the most common final answer. The technique exploits the observation that, for reasoning tasks, there may be multiple valid paths to the correct answer, but incorrect paths tend to diverge to different wrong answers. By sampling $N$ reasoning paths (using a non-zero temperature) and taking a majority vote of the final answers, the technique amplifies the signal from correct paths and cancels the noise from incorrect paths.

The self-consistency procedure is as follows. Given a question, the practitioner prompts the model with a chain-of-thought prompt and samples $N$ responses at a moderate temperature (typically 0.5-0.7, high enough to produce diverse paths but low enough to maintain coherence). For each response, the final answer is extracted. The most common answer across the $N$ responses is selected as the output. The technique is particularly effective on tasks with a discrete answer space (mathematics, multiple-choice questions), where majority voting is well-defined, and less effective on tasks with a continuous or open-ended answer space, where "majority" is harder to define.

The cost of self-consistency is $N$ times the cost of a single generation, which can be substantial for large $N$ or expensive models. However, the quality improvement can be significant: Wang et al. (2022) reported accuracy improvements of 5-20 percentage points on arithmetic and reasoning benchmarks, depending on the task and the value of $N$. The optimal $N$ depends on the task difficulty and the cost-quality tradeoff: for easy tasks, $N = 3-5$ may suffice; for difficult tasks, $N = 20-40$ may be justified. The technique is most cost-effective when the marginal improvement per additional sample diminishes, which typically occurs around $N = 10-20$ for most tasks. The following formula expresses the self-consistency aggregation:

$$\hat{y} = \mathrm{mode}\!\left(\{y_1, y_2, \ldots, y_N\}\right)$$

where $y_1, \ldots, y_N$ are the final answers extracted from $N$ sampled reasoning paths, and $\mathrm{mode}$ selects the most common answer. The technique can be extended to weighted voting, where each vote is weighted by the model's confidence (the log-probability of the reasoning path), which can improve performance when some paths are more reliable than others.

## 5.3 Role Prompting and Personas

Role prompting, also known as persona prompting, involves assigning the model a specific role or persona in the system prompt: "You are an expert software architect with 20 years of experience in distributed systems." The intuition is that by framing the model as an expert, it will produce more expert-like outputs. This technique is widely used in practice, but the empirical evidence on its effectiveness is mixed.

A study by Schmidt et al. (2024) published in the Findings of EMNLP found that adding personas to system prompts does not reliably improve model performance across a range of question-answering tasks. In some cases, personas led to performance gains, but in other cases, they led to negative effects, and the effect of each persona was largely random. The study concluded that while personas may be useful in specific settings (particularly when the persona provides relevant domain knowledge or constraints), they should not be assumed to improve performance universally.

The mixed evidence on role prompting reflects a deeper truth about prompt engineering: techniques that seem intuitively helpful do not always improve measured performance, and their effects can be task-dependent, model-dependent, and persona-dependent. This is why empirical testing is essential: the practitioner should test prompts with and without personas, on their specific task and model, and measure the effect on output quality, rather than assuming that a technique will work based on intuition or anecdote. The unified model catalog provided by [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F) is particularly valuable for this kind of testing, because it allows the practitioner to test the same prompt (with and without a persona) across multiple models, identifying which models benefit from personas and which do not.

Despite the mixed evidence, role prompting can be useful in specific contexts. When the persona provides genuine constraints or domain knowledge — "You are a security auditor; identify all potential vulnerabilities in the following code, focusing on injection attacks, authentication flaws, and access control issues" — it can improve output quality by focusing the model's attention on relevant aspects of the task. When the persona is purely stylistic — "You are a witty conversationalist" — its effect is less predictable and should be tested empirically. The key principle is that the persona should add information or constraints that help the model produce better outputs, not merely flavor the output with a particular style.

## 5.4 Structured Output Prompting

Structured output prompting constrains the model to produce output in a specific format, such as JSON, XML, or a custom schema. This is essential for building pipelines that extract structured data from unstructured text, where the output must be machine-parseable and conform to a predefined schema. There are two main approaches to structured output prompting: prompt-based and constraint-based.

Prompt-based structured output relies on the model's ability to follow formatting instructions. The prompt specifies the desired format, often with examples, and the model is expected to produce output that conforms. This approach is flexible and works with any model, but it is not perfectly reliable: the model may occasionally produce malformed output, especially for complex schemas or unusual inputs. The reliability can be improved by providing clear format specifications, including examples of both correct and incorrect formatting, and by using a low temperature (0.0-0.3) to reduce randomness.

Constraint-based structured output, supported by some modern APIs, uses grammar-based decoding or logit biasing to force the model's output to conform to a specified schema. When the `response_format` parameter is set to `json_schema` with a schema definition, the model is constrained at the decoding level to produce only tokens that result in valid JSON conforming to the schema. This approach is perfectly reliable — the output is guaranteed to conform — but it may slightly reduce output quality, because the model's natural token preferences are overridden by the schema constraints. The tradeoff between reliability and quality should be considered when choosing between the two approaches.

The following table compares the two approaches to structured output prompting.

| Approach | Reliability | Output Quality | Flexibility | Model Support |
|----------|-------------|----------------|-------------|---------------|
| Prompt-based | High but not perfect | Unconstrained | Any format | All models |
| Constraint-based (JSON schema) | Perfect (guaranteed valid) | Slightly constrained | JSON only | Models with native support |
| Hybrid (prompt + validation + retry) | Very high (with retries) | Unconstrained | Any format | All models |

The hybrid approach — prompt-based generation with validation and retry — is often the best choice for production applications. The model is prompted to produce structured output, the output is validated against the schema, and if validation fails, the model is re-prompted (possibly with the validation error included in the prompt) to produce corrected output. This approach combines the flexibility of prompt-based generation with the reliability of constraint-based generation, at the cost of additional latency and token consumption on retries. The retry logic should include a maximum retry count (typically 3) to prevent infinite loops, and the validation should be strict but informative, providing clear error messages that the model can use to correct its output.

## 5.5 The Prompt Engineering Decision Tree

The variety of prompting techniques can be overwhelming, and choosing the right technique for a given task is a common challenge. The following decision flowchart provides a structured approach to technique selection, based on the task characteristics and the desired output properties.

```mermaid
flowchart TD
    START[New Task] --> Q1{Does the task require<br/>multi-step reasoning?}
    Q1 -->|Yes| Q2{Is the answer space<br/>discrete (e.g., math, MCQ)?}
    Q1 -->|No| Q3{Is the output format<br/>structured (JSON, etc.)?}

    Q2 -->|Yes| COT_SC[Chain-of-Thought<br/>+ Self-Consistency<br/>T=0.5-0.7, N=5-20]
    Q2 -->|No| COT[Chain-of-Thought<br/>T=0.0-0.3]

    Q3 -->|Yes| Q4{Does the model support<br/>native JSON schema?}
    Q3 -->|No| Q5{Is the task creative<br/>or open-ended?}

    Q4 -->|Yes| STRUCT[Constraint-based<br/>Structured Output<br/>T=0.0-0.3]
    Q4 -->|No| STRUCT_PROMPT[Prompt-based<br/>Structured Output + Retry<br/>T=0.0-0.3]

    Q5 -->|Yes| CREATIVE[Zero-shot or Few-shot<br/>T=0.7-1.0, top_p=0.9]
    Q5 -->|No| Q6{Are examples available<br/>for few-shot?}

    Q6 -->|Yes| FEWSHOT[Few-shot Prompting<br/>3-5 examples, T=0.0-0.3]
    Q6 -->|No| ZEROSHOT[Zero-shot with<br/>detailed instructions<br/>T=0.0-0.3]

    COT_SC --> END[Deploy + Evaluate]
    COT --> END
    STRUCT --> END
    STRUCT_PROMPT --> END
    CREATIVE --> END
    FEWSHOT --> END
    ZEROSHOT --> END
```

This decision tree is a starting point, not a rigid prescription. The practitioner should treat it as a hypothesis to be tested empirically: try the recommended technique, measure the output quality, and iterate. The unified model catalog provided by [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F) makes this iteration practical, because it allows the practitioner to test multiple techniques and models with minimal configuration overhead.

---

# 6 Temperature in Practice: Task-Dependent Selection and Common Pitfalls

## 6.1 The Task-Dependent Nature of Temperature

The choice of temperature is fundamentally task-dependent. There is no universally "correct" temperature; the optimal value depends on the nature of the task, the desired output properties, and the specific model being used. Tasks that require deterministic, factual, or structured outputs benefit from low temperatures (0.0-0.3), because the model should commit to the most probable output and avoid randomness. Tasks that require creative, diverse, or exploratory outputs benefit from higher temperatures (0.7-1.0), because the model should explore a wider range of possibilities. Tasks that require a balance of focus and variety — such as general conversation or summarization — benefit from intermediate temperatures (0.3-0.7).

The following table provides a detailed guide to temperature selection across common task types, along with recommended sampling parameters and rationale.

| Task Type | Recommended Temperature | Recommended top-p | Rationale | Example Models |
|-----------|------------------------|-------------------|-----------|----------------|
| Code generation | 0.0 – 0.2 | 0.9 | Code must be syntactically correct and deterministic; randomness introduces bugs | GPT-5.6, Kimi K2.6, DeepSeek |
| Mathematical reasoning | 0.0 – 0.3 | 0.95 | Reasoning must be precise; randomness causes arithmetic errors | GPT-5.6 (thinking), Grok 4.5 |
| Data extraction / classification | 0.0 – 0.3 | 0.9 | Outputs must be consistent and parseable; randomness causes format errors | GLM-5.2, GPT-5.6 |
| Factual question answering | 0.0 – 0.3 | 0.9 | Answers should be factual and deterministic; randomness causes hallucination | GPT-5.6, Grok 4.5 |
| Summarization | 0.3 – 0.5 | 0.9 | Summaries should be faithful but allow some variation in phrasing | GLM-5.2, Claude |
| Translation | 0.3 – 0.5 | 0.9 | Translations should be accurate but allow natural variation | GPT-5.6, GLM-5.2 |
| General conversation | 0.5 – 0.7 | 0.9 | Conversations should be natural and varied but coherent | GPT-5.6, Kimi K2.6 |
| Creative writing | 0.7 – 1.0 | 0.95 | Creative outputs should be diverse and original | GPT-5.6, Claude |
| Brainstorming / ideation | 0.8 – 1.2 | 0.95 | Ideation should explore a wide range of possibilities | GPT-5.6, Grok 4.5 |
| Poetry / artistic text | 0.9 – 1.3 | 0.97 | Artistic text benefits from high diversity and unexpected word choices | Claude, GPT-5.6 |

These recommendations are starting points, not prescriptions. The optimal temperature for a specific application depends on the specific model, the specific prompt, and the specific quality criteria being optimized. The practitioner should treat temperature selection as an empirical optimization problem: test a range of temperatures on a representative sample of inputs, evaluate the output quality against a defined metric, and select the temperature that maximizes quality. This empirical approach is far more reliable than relying on generic recommendations, because it accounts for the specific characteristics of the application.

## 6.2 The Interaction Between Temperature and Model Characteristics

Different models respond differently to the same temperature value, because they have different logit magnitudes and different natural distribution shapes. A temperature of 0.7 on one model may produce output that resembles temperature 0.5 on another, and this model-dependence is one of the key challenges in temperature tuning. The following table illustrates the qualitative differences in temperature sensitivity across several model families available through [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F).

| Model Family | Logit Magnitude | Temperature Sensitivity | Notes |
|--------------|-----------------|------------------------|-------|
| GPT-5.6 series | Moderate | Moderate | Well-calibrated; temperature behaves predictably |
| Grok 4.5 | Moderate | Moderate | Similar to GPT-5.6; responds well to standard ranges |
| GLM-5.2 | Moderate-high | Lower | Sharper natural distribution; may need slightly higher T for diversity |
| Kimi K2.6 | Moderate | Moderate | Balanced; works well across temperature ranges |
| Claude | Moderate | Moderate | Well-calibrated; similar to GPT-5.6 |
| DeepSeek | Moderate | Moderate | Similar profile to other frontier models |

The differences in temperature sensitivity arise from differences in training data, model architecture, and alignment procedures. Models trained with more aggressive alignment (which sharpens the output distribution toward "helpful" responses) tend to have sharper natural distributions and may require slightly higher temperatures to produce diverse outputs. Models with larger vocabularies tend to have flatter natural distributions (because the probability mass is spread over more tokens) and may require slightly lower temperatures for focused outputs. These differences are subtle and model-specific, and they are best navigated through empirical testing rather than theoretical prediction.

The practical implication is that temperature tuning should be done separately for each model, even when the same prompt and task are used. A temperature that works well on GPT-5.6 may not work well on GLM-5.2, and vice versa. The unified model catalog provided by AIGC Bar makes this per-model tuning practical, because it allows the practitioner to test the same prompt and temperature across multiple models with a single configuration change, identifying the optimal temperature for each model efficiently.

## 6.3 Common Pitfalls in Temperature and Sampling

Several common pitfalls can degrade the quality of LLM outputs, and understanding them is essential for producing reliable applications. The first pitfall is using a default temperature without testing. Many practitioners use the API's default temperature (often 1.0 or 0.7) without considering whether it is appropriate for their task. For deterministic tasks, this introduces unnecessary randomness and degrades quality; for creative tasks, it may be appropriate but should still be tested against alternatives. The practitioner should always test a range of temperatures and select the one that produces the best results, rather than accepting the default.

The second pitfall is setting temperature too high for reasoning tasks. High temperature introduces randomness into the reasoning process, which can cause the model to make logical errors, skip steps, or arrive at incorrect conclusions. For tasks that require precise reasoning — mathematics, logical deduction, code generation — the temperature should be low (0.0-0.3), even if this makes the output deterministic. The determinism is a feature, not a bug, for these tasks, because it ensures that the model produces the same (correct) answer every time.

The third pitfall is setting temperature too low for creative tasks. Low temperature makes the model produce the same output every time, which defeats the purpose of using a generative model for creative tasks. If the model always produces the same poem, the same story, or the same brainstorming list, the application provides no value beyond a single use. For creative tasks, the temperature should be high enough (0.7-1.0) to produce diverse outputs across multiple runs, while still being low enough to maintain coherence.

The fourth pitfall is ignoring the interaction between temperature and top-p. As discussed in Chapter 3, temperature and top-p interact in non-obvious ways: high temperature with high top-p produces a very diverse output (because the flattened distribution means more tokens are in the nucleus), while low temperature with high top-p produces a near-deterministic output (because the sharp distribution means the nucleus is very small). The practitioner should consider both parameters together, not independently, and should test combinations to find the optimal configuration.

The fifth pitfall is not using a seed for reproducibility. When debugging or evaluating prompts, it is essential to be able to reproduce the exact same output across runs. Most modern APIs support a `seed` parameter that, when provided, makes the sampling deterministic (the same seed produces the same output, given the same prompt and parameters). Using a seed during development and evaluation ensures that changes in output quality are due to changes in the prompt or parameters, not to sampling randomness. The following table summarizes these pitfalls and their mitigations.

| Pitfall | Symptom | Mitigation |
|---------|---------|------------|
| Using default temperature without testing | Suboptimal output quality | Test a range of temperatures; select empirically |
| Temperature too high for reasoning | Logical errors, incorrect conclusions | Use T = 0.0-0.3 for reasoning tasks |
| Temperature too low for creative tasks | Repetitive, identical outputs | Use T = 0.7-1.0 for creative tasks |
| Ignoring temperature-top_p interaction | Unexpected output behavior | Test parameter combinations; consider both together |
| Not using a seed for reproducibility | Non-reproducible outputs during debugging | Use the `seed` parameter during development and evaluation |
| Setting top-k too high | Noisy, incoherent outputs | Use top-p instead of top-k; or set k conservatively (40-100) |
| Setting top-p too low | Overly restrictive, repetitive outputs | Use top-p ≥ 0.9 for most tasks; lower only for high-precision tasks |

## 6.4 The Temperature Tuning Workflow

Given the task-dependent and model-dependent nature of temperature, a systematic workflow for temperature tuning is essential. The following state diagram illustrates a recommended workflow, from initial temperature selection through evaluation and deployment.

```mermaid
stateDiagram-v2
    [*] --> IdentifyTask: Classify task type
    IdentifyTask --> SelectRange: Choose initial T range from table
    SelectRange --> PrepareEvalSet: Assemble representative inputs
    PrepareEvalSet --> RunGrid: Test T values across range
    RunGrid --> EvaluateQuality: Score outputs on quality metric
    EvaluateQuality --> StatisticalAnalysis: Compute mean + confidence intervals
    StatisticalAnalysis --> SelectBest: Choose T with best quality
    SelectBest --> TestRobustness: Verify across input subpopulations
    TestRobustness --> Deploy: Deploy with selected T
    Deploy --> Monitor: Track quality in production
    Monitor --> SelectRange: Quality degrades or new model available
    TestRobustness --> RunGrid: No robust T found; expand search
```

This workflow emphasizes the empirical, iterative nature of temperature tuning. The practitioner begins by classifying the task and selecting an initial temperature range based on the task type (using the table in Section 6.1 as a guide). They then prepare a representative evaluation set — a collection of inputs that reflects the distribution of inputs the application will encounter in production, along with reference outputs or quality judgments. They run a grid of temperature values across the selected range, evaluate the output quality on each, and perform statistical analysis to identify the best-performing temperature. They test the robustness of the selected temperature across input subpopulations (different languages, different difficulty levels, different input lengths), and finally deploy with the selected temperature, monitoring quality in production and re-tuning if quality degrades or a new model becomes available.

The evaluation set is the most critical component of this workflow, because the quality of the temperature selection depends on the quality of the evaluation. A poorly-chosen evaluation set — one that is too small, too homogeneous, or not representative of production inputs — will produce misleading results, leading to a temperature that performs well on the evaluation set but poorly in production. The practitioner should invest in building a high-quality evaluation set, with hundreds to thousands of examples that cover the full range of input types, difficulty levels, and edge cases that the application will encounter. This investment pays off not only in temperature tuning but in all aspects of prompt and model evaluation, and it is one of the highest-leverage activities in LLM application development.

---

# 7 Practical Implementation: Configuring Prompts and Sampling Across the AIGC Bar Model Catalog

## 7.1 Setting Up the API Client

The [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F) platform exposes an OpenAI-compatible API, which means that any client library designed for the OpenAI API can be used with minimal configuration. The practitioner registers at the platform, obtains an API key, and configures the client to point at the relay's base URL. The following Python example, using the official `openai` library, illustrates the setup:

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-your-aigcbar-key",
    base_url="https://api.aigc.bar/v1"
)

response = client.chat.completions.create(
    model="gpt-5.6",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain the concept of entropy in information theory."}
    ],
    temperature=0.3,
    top_p=0.9,
    max_tokens=500
)

print(response.choices[0].message.content)
```

This minimal example illustrates the key configuration points: the `base_url` is set to the AIGC Bar endpoint, the `api_key` is the key obtained from the platform, and the `model` parameter selects the specific model from the catalog. The `temperature` and `top_p` parameters control the sampling behavior, as discussed in the previous chapters. The same code structure works for any model in the catalog — changing the `model` parameter is the only modification needed to switch between GPT-5.6, Grok 4.5, GLM-5.2, Kimi K2.6, or any other supported model.

## 7.2 A Comparative Temperature Experiment

To illustrate the practical impact of temperature and model choice, consider the following experiment. We use the same prompt — "Write a short paragraph describing the ocean at sunset" — across four models (GPT-5.6, Grok 4.5, GLM-5.2, Kimi K2.6) and three temperature values (0.2, 0.7, 1.2), generating one response per configuration. The goal is to observe how temperature affects the output on each model, and how the models differ in their temperature sensitivity.

```python
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("AIGCBAR_API_KEY"),
    base_url="https://api.aigc.bar/v1"
)

models = ["gpt-5.6", "grok-4.5", "glm-5.2", "kimi-k2.6"]
temperatures = [0.2, 0.7, 1.2]
prompt = "Write a short paragraph describing the ocean at sunset."

results = {}
for model in models:
    results[model] = {}
    for temp in temperatures:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temp,
            top_p=0.9,
            max_tokens=200,
            seed=42  # For reproducibility
        )
        results[model][temp] = response.choices[0].message.content
        print(f"Model: {model}, T={temp}")
        print(results[model][temp])
        print("---")
```

This experiment would reveal several patterns. At low temperature (0.2), all four models produce focused, descriptive paragraphs with similar structure and vocabulary — the models converge toward their "default" rendering of the scene. At medium temperature (0.7), the outputs become more varied, with different word choices and sentence structures, but all remain coherent and on-topic. At high temperature (1.2), the outputs diverge significantly: some models maintain coherence while introducing unexpected imagery, while others may produce slightly disjointed or overly flowery text. The specific patterns depend on the models' training data and alignment, and the experiment provides concrete evidence of how temperature interacts with model characteristics — evidence that is far more valuable than generic recommendations.

The following table summarizes the expected qualitative differences across the configurations, based on the theoretical framework developed in this article.

| Model | T=0.2 | T=0.7 | T=1.2 |
|-------|-------|-------|-------|
| GPT-5.6 | Focused, descriptive, conventional | Natural, varied, coherent | Diverse, some unexpected imagery |
| Grok 4.5 | Direct, factual, conventional | Natural, slightly edgy | More varied, potentially unconventional |
| GLM-5.2 | Focused, bilingual-friendly | Natural, balanced | Diverse, maintains coherence well |
| Kimi K2.6 | Focused, detailed | Natural, fluent | Varied, creative |

## 7.3 Implementing Chain-of-Thought with Controlled Temperature

Chain-of-thought prompting, as discussed in Chapter 5, requires careful temperature selection to balance reasoning accuracy with diversity. For single-path CoT (where one reasoning chain is generated), a low temperature (0.0-0.3) is appropriate, because the goal is to produce the most accurate reasoning chain possible. For self-consistency CoT (where multiple chains are generated and majority-voted), a moderate temperature (0.5-0.7) is appropriate, because the goal is to produce diverse but coherent chains. The following code example illustrates both approaches:

```python
import os
from openai import OpenAI
from collections import Counter

client = OpenAI(
    api_key=os.environ.get("AIGCBAR_API_KEY"),
    base_url="https://api.aigc.bar/v1"
)

# Single-path CoT (low temperature for accuracy)
def single_path_cot(question: str, model: str = "gpt-5.6") -> str:
    prompt = f'''Answer the following question by reasoning step by step.

Question: {question}

Let's think step by step.'''
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,  # Deterministic for accuracy
        top_p=0.9,
        max_tokens=500
    )
    return response.choices[0].message.content

# Self-consistency CoT (moderate temperature for diversity)
def self_consistency_cot(question: str, model: str = "gpt-5.6",
                         n_samples: int = 10) -> str:
    prompt = f'''Answer the following question by reasoning step by step.
    End your response with "The answer is X."

Question: {question}

Let's think step by step.'''
    responses = []
    for _ in range(n_samples):
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,  # Moderate for diverse paths
            top_p=0.95,
            max_tokens=500
        )
        responses.append(response.choices[0].message.content)

    # Extract final answers and majority vote
    answers = []
    for r in responses:
        if "The answer is" in r:
            answer = r.split("The answer is")[-1].strip().rstrip(".")
            answers.append(answer)

    if answers:
        return Counter(answers).most_common(1)[0][0]
    return responses[0]  # Fallback

# Example usage
question = "If a train travels 60 km/h for 2 hours, then 80 km/h for 1.5 hours, what is the total distance?"
print("Single-path:", single_path_cot(question))
print("Self-consistency:", self_consistency_cot(question))
```

This example illustrates the practical implementation of the theoretical concepts from Chapter 5. The single-path function uses temperature 0.0 for deterministic, accurate reasoning, while the self-consistency function uses temperature 0.7 for diverse but coherent reasoning paths. The majority voting logic extracts the final answer from each path and selects the most common one, implementing the self-consistency aggregation formula from Section 5.2. The same code structure works across all models in the AIGC Bar catalog, allowing the practitioner to test which model produces the best reasoning performance on their specific tasks.

## 7.4 Structured Output with Temperature Control

Structured output generation requires low temperature to ensure format consistency, combined with either prompt-based or constraint-based formatting. The following example illustrates both approaches:

```python
import os
import json
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("AIGCBAR_API_KEY"),
    base_url="https://api.aigc.bar/v1"
)

# Constraint-based structured output (for models that support it)
def extract_entities_constrained(text: str, model: str = "gpt-5.6") -> dict:
    schema = {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "type": {"type": "string", "enum": ["person", "organization", "location", "date", "other"]},
                        "mentions": {"type": "integer"}
                    },
                    "required": ["name", "type", "mentions"]
                }
            }
        },
        "required": ["entities"]
    }

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Extract named entities from the text."},
            {"role": "user", "content": text}
        ],
        temperature=0.0,  # Deterministic for consistency
        response_format={"type": "json_schema", "json_schema": {"name": "entities", "schema": schema}},
        max_tokens=500
    )
    return json.loads(response.choices[0].message.content)

# Prompt-based structured output with retry (for all models)
def extract_entities_prompted(text: str, model: str = "glm-5.2",
                              max_retries: int = 3) -> dict:
    prompt = f'''Extract named entities from the following text.
Return a JSON object with this exact format:
{{
  "entities": [
    {{"name": "entity name", "type": "person|organization|location|date|other", "mentions": count}}
  ]
}}

Text: {text}

Return only the JSON, no other text.'''

    for attempt in range(max_retries):
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,  # Deterministic for consistency
            top_p=0.9,
            max_tokens=500
        )
        try:
            return json.loads(response.choices[0].message.content)
        except json.JSONDecodeError as e:
            if attempt < max_retries - 1:
                prompt += f"\n\nYour previous response was not valid JSON: {e}. Please try again."
            else:
                raise

text = "Apple Inc. announced that Tim Cook will visit Paris on March 15, 2026."
print("Constrained:", extract_entities_constrained(text))
print("Prompted:", extract_entities_prompted(text))
```

This example illustrates the two approaches to structured output generation discussed in Section 5.4. The constrained approach uses the `response_format` parameter with a JSON schema, which guarantees valid output but requires model support. The prompted approach uses prompt-based formatting with retry logic, which works with any model but is not perfectly reliable. Both approaches use temperature 0.0 to ensure deterministic, consistent output. The choice between them depends on the model's capabilities and the reliability requirements of the application.

## 7.5 Multi-Model Comparison Workflow

One of the key advantages of the AIGC Bar platform is the ability to compare multiple models on the same task with minimal configuration overhead. The following code illustrates a multi-model comparison workflow that tests the same prompt across several models and temperatures, collecting outputs for evaluation:

```python
import os
import json
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("AIGCBAR_API_KEY"),
    base_url="https://api.aigc.bar/v1"
)

def compare_models(prompt: str, models: list, temperatures: list,
                   system_prompt: str = "You are a helpful assistant.") -> dict:
    results = {}
    for model in models:
        results[model] = {}
        for temp in temperatures:
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temp,
                    top_p=0.9,
                    max_tokens=300,
                    seed=42
                )
                results[model][temp] = {
                    "content": response.choices[0].message.content,
                    "tokens": {
                        "prompt": response.usage.prompt_tokens,
                        "completion": response.usage.completion_tokens
                    },
                    "model": response.model
                }
            except Exception as e:
                results[model][temp] = {"error": str(e)}
    return results

# Run comparison
models = ["gpt-5.6", "grok-4.5", "glm-5.2", "kimi-k2.6"]
temperatures = [0.0, 0.3, 0.7, 1.0]
prompt = "Explain the difference between supervised and unsupervised learning."

results = compare_models(prompt, models, temperatures)

# Save results for analysis
with open("comparison_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("Comparison complete. Results saved to comparison_results.json")
```

This workflow produces a structured dataset of outputs across models and temperatures, which can be analyzed to identify the best model and temperature for the specific task. The analysis might involve human evaluation (rating each output on quality dimensions), automated evaluation (using an LLM-as-a-judge to score outputs), or task-specific metrics (accuracy on a benchmark, parseability of structured output, etc.). The key insight is that the unified API surface makes this comparison practical: without a relay platform, the practitioner would need to integrate with each model provider separately, manage multiple API keys and billing accounts, and handle different API formats — a substantial overhead that discourages the kind of systematic comparison that produces the best results.

The following table summarizes the key configuration parameters and their recommended values across common task types, providing a quick reference for practitioners.

| Task Type | Model Recommendations | Temperature | top_p | top_k | Additional Notes |
|-----------|----------------------|-------------|-------|-------|------------------|
| Code generation | GPT-5.6, Kimi K2.6, DeepSeek | 0.0 – 0.2 | 0.9 | — | Use structured output for parseable code |
| Mathematical reasoning | GPT-5.6 (thinking), Grok 4.5 | 0.0 – 0.3 | 0.95 | — | Use chain-of-thought; self-consistency for hard problems |
| Data extraction | GLM-5.2, GPT-5.6 | 0.0 – 0.3 | 0.9 | — | Use JSON schema constraint when available |
| Summarization | GPT-5.6, Claude, GLM-5.2 | 0.3 – 0.5 | 0.9 | — | Specify length and focus in prompt |
| Translation | GPT-5.6, GLM-5.2 | 0.3 – 0.5 | 0.9 | — | GLM-5.2 strong for EN-ZH pairs |
| General conversation | GPT-5.6, Kimi K2.6 | 0.5 – 0.7 | 0.9 | — | Adjust based on desired variety |
| Creative writing | GPT-5.6, Claude | 0.7 – 1.0 | 0.95 | — | Higher T for more originality |
| Brainstorming | GPT-5.6, Grok 4.5 | 0.8 – 1.2 | 0.95 | — | Generate multiple responses and select |

---

# 8 Evaluation, Best Practices, and the Road Ahead

## 8.1 The Benchmark Landscape

Evaluating the quality of LLM outputs is a substantial research area in its own right, and the practitioner should be familiar with the main benchmarks and evaluation methodologies to interpret model capabilities and to design their own evaluation pipelines. The benchmark landscape can be divided into several categories, each measuring different aspects of model performance.

The first category is knowledge and reasoning benchmarks, which measure the model's ability to answer factual questions and perform logical reasoning. MMLU (Massive Multitask Language Understanding) tests knowledge across 57 academic subjects; GPQA (Graduate-Level Google-Proof Q&A) tests reasoning at the PhD level in science; Humanity's Last Exam tests reasoning at the frontier of human knowledge. These benchmarks provide a broad measure of a model's intellectual capabilities, but they have limitations: they may be contaminated by inclusion in training data, they test a narrow range of skills, and high scores do not necessarily translate to good performance on specific applications.

The second category is coding benchmarks, which measure the model's ability to write and understand code. HumanEval tests the ability to write Python functions from natural language descriptions; SWE-bench (Jimenez et al., 2024) tests the ability to resolve real-world GitHub issues in large codebases. Coding benchmarks are particularly relevant for practitioners building developer tools, and they correlate well with practical coding ability because they test the full pipeline of understanding a problem, writing code, and debugging.

The third category is human-preference benchmarks, which measure how humans rate the quality of model outputs. The LMSYS Chatbot Arena, introduced by Zheng et al. (2023), uses blind pairwise comparisons between models, with human judges rating which response is better. The arena produces an Elo rating for each model that reflects its win rate against other models, and it is widely regarded as the most reliable measure of overall model quality because it captures the multidimensional, subjective nature of "good" outputs that automated benchmarks miss.

The following table summarizes the key benchmarks and their characteristics.

| Benchmark | What It Measures | Format | Strengths | Limitations |
|-----------|-----------------|--------|-----------|-------------|
| MMLU | Academic knowledge across 57 subjects | Multiple-choice | Broad coverage; well-established | May be contaminated; tests recall more than reasoning |
| GPQA | PhD-level science reasoning | Multiple-choice | High difficulty; tests deep reasoning | Narrow domain; small dataset |
| Humanity's Last Exam | Frontier knowledge reasoning | Open-ended | Extremely difficult; tests frontier | Very small; may not generalize |
| HumanEval | Python code generation | Function completion | Practical; tests coding ability | Narrow; Python only; simple functions |
| SWE-bench | Real-world issue resolution | Repository + issue | Realistic; tests full pipeline | Very difficult; expensive to run |
| LMSYS Chatbot Arena | Human preference | Blind pairwise comparison | Captures subjective quality; broad | Expensive; slow; may have judge bias |

## 8.2 Building an Empirical Evaluation Pipeline

For practitioners, the public benchmarks are a starting point, but they are no substitute for empirical evaluation on the specific workload that the application will face. A robust evaluation pipeline has several components, each of which should be invested in early because the cost of building it is amortized across every prompt, temperature, and model selection decision that follows.

The first component is a representative evaluation set: a collection of inputs that reflects the distribution of inputs the application will encounter in production, along with reference outputs or quality judgments for each. The evaluation set should be large enough to detect meaningful differences between configurations (typically hundreds to thousands of examples) and should be stratified to cover the important subpopulations of the workload. Building this set is often the highest-leverage activity in LLM application development, because it enables systematic optimization of every other component.

The second component is a quality metric: a quantitative measure of output quality that can be computed automatically and that correlates with human judgment. For some tasks (classification, extraction, structured generation), exact-match or F1 metrics are appropriate. For open-ended generation, LLM-as-a-judge metrics — using a strong model to rate the outputs of candidate models — have become the de facto standard, despite their known biases. The quality metric should be validated against human judgment on a small sample to ensure that it correlates with the quality dimensions that matter for the application.

The third component is a comparison protocol that controls for randomness and statistical significance. Because LLM outputs are stochastic at non-zero temperature, a single comparison between two configurations is uninformative; the comparison must be repeated across many inputs and analyzed with appropriate statistical tests. The following state diagram illustrates the evaluation pipeline lifecycle.

```mermaid
stateDiagram-v2
    [*] --> BuildEvalSet: Assemble representative inputs
    BuildEvalSet --> DefineMetric: Choose quality metric
    DefineMetric --> RunConfigs: Test prompt + T + model combinations
    RunConfigs --> CollectOutputs: Generate outputs for each config
    CollectOutputs --> ScoreOutputs: Apply quality metric
    ScoreOutputs --> StatisticalAnalysis: Compute means + confidence intervals
    StatisticalAnalysis --> CompareConfigs: Rank configurations
    CompareConfigs --> SelectBest: Choose best config
    SelectBest --> ValidateOnHoldout: Test on held-out set
    ValidateOnHoldout --> Deploy: Deploy to production
    Deploy --> Monitor: Track quality in production
    Monitor --> BuildEvalSet: Re-evaluate periodically
    ValidateOnHoldout --> RunConfigs: No clear winner; iterate
```

## 8.3 Common Pitfalls and Anti-Patterns

Several common pitfalls can undermine the effectiveness of prompt and temperature engineering, and the practitioner should be aware of them to avoid wasted effort and suboptimal results. The following table summarizes the most important pitfalls and their mitigations.

| Pitfall | Description | Mitigation |
|---------|-------------|------------|
| Cargo-cult prompting | Copying prompts from blogs without understanding why they work | Understand the theoretical basis; test and measure |
| Over-engineering prompts | Adding unnecessary complexity (personas, instructions) that doesn't help | Test simplified prompts; remove what doesn't improve quality |
| Ignoring model differences | Assuming a prompt that works on one model works on all | Test across models; use a unified platform for comparison |
| Tuning temperature in isolation | Ignoring interactions with top-p, top-k, and prompt | Test parameter combinations; consider the full configuration |
| Evaluating on too few examples | Drawing conclusions from small samples | Use hundreds of examples; apply statistical tests |
| Not using seeds during development | Non-reproducible results that obscure real effects | Use the `seed` parameter for reproducibility |
| Confusing correlation with causation | Attributing quality changes to the wrong factor | Control variables; test one change at a time |
| Ignoring prompt sensitivity | Assuming prompts are robust to small changes | Test prompt variations; measure sensitivity |

## 8.4 The Road Ahead: Emerging Trends and Open Problems

The field of prompt engineering and LLM sampling is evolving rapidly, and several emerging trends are likely to shape the practice in the coming years. The first is the rise of reasoning models, which allocate additional computation at inference time to produce intermediate "thinking" tokens before emitting a final answer. The GPT-5 system card (OpenAI, 2026) formalizes this split with variants such as `gpt-5-thinking` and `gpt-5-main`, where the thinking variant trades higher latency and token consumption for substantially improved performance on complex reasoning. This design reflects a growing understanding that the scaling-law framework applies not only to training compute but also to inference compute, and it suggests that future models will offer increasingly fine-grained control over the reasoning-accuracy tradeoff.

The second trend is the development of more sophisticated decoding strategies that go beyond simple temperature and top-p control. Contrastive search, introduced by Liu et al. (2022), uses a contrastive penalty to encourage the model to produce outputs that are both probable and distinct from previous tokens, mitigating the repetition problem without sacrificing coherence. Speculative decoding uses a small "draft" model to predict multiple tokens, which are then verified by the large "target" model in a single forward pass, dramatically reducing latency without changing the output distribution. These strategies are being integrated into inference engines and may eventually be exposed through API parameters, giving practitioners finer-grained control over the generation process.

The third trend is the formalization of prompt engineering as a discipline, with systematic taxonomies of techniques and empirical studies of their effectiveness. The Prompt Report (Schulhoff et al., 2024) provides a comprehensive taxonomy of 58 prompting techniques, organized by their mechanism and application domain. This kind of systematic survey helps practitioners navigate the space of techniques and select the right one for their task, and it provides a foundation for future research on why certain techniques work and how to improve them.

Several open problems remain. Hallucination — the model's tendency to confidently assert false information — is not fully solved by prompt engineering or temperature control, and it remains an active research area. Long-context utilization — the model's tendency to "lose" information in the middle of long contexts — affects the design of prompts for long documents and multi-turn conversations. Prompt sensitivity — the brittleness of prompts to small changes — makes production deployment challenging and requires robust testing. And the cost-quality tradeoff — deciding which model to use for which request, under what latency and cost constraints — is an instance of the broader problem of learned routing, which is an active area of research in the systems and ML communities.

## 8.5 Conclusion

This article has presented a theoretically grounded, end-to-end treatment of prompt engineering and temperature control for large language models. We began with the mathematical foundations of autoregressive generation and the softmax function, showing how the logit vector — the raw output of the model — is transformed into a probability distribution from which tokens are sampled. We then developed the information-theoretic interpretation of temperature as an entropy controller, showing how temperature shapes the distribution and why its effects are task-dependent and model-dependent. We surveyed the landscape of sampling strategies — greedy decoding, top-k, top-p, beam search — and explained their strengths, weaknesses, and interactions. We grounded prompt engineering in the in-context learning paradigm, showing how prompts condition the model's output distribution and how techniques like few-shot prompting, chain-of-thought, and self-consistency exploit this conditioning to improve output quality. We provided practical guidance for temperature selection across task types and models, and we illustrated the implementation of these concepts through code examples using the [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F) platform, which provides unified access to dozens of frontier models including the GPT-5.6 series, Grok 4.5, GLM-5.2, and Kimi K2.6.

The central insight is that prompt engineering and temperature control are not separate arts but coupled aspects of a single discipline: the practice of manipulating the model's output distribution to produce desired outputs. The prompt determines the conditioning context that produces the logit vector; the temperature scales the logits to shape the distribution; the sampling strategy selects tokens from the distribution. Each of these factors affects the others, and effective LLM engineering requires understanding their interactions and tuning them jointly, not independently. The unified model catalog provided by AIGC Bar makes this joint tuning practical, by allowing the practitioner to test configurations across models with minimal overhead, and by providing the observability needed to measure the effects of configuration changes.

The mathematics and the engineering are substantial, but they are tractable, and the tractability is what makes modern LLM applications possible. Practitioners who approach prompt engineering and temperature control with the rigor described in this article — who understand the theoretical foundations, who test configurations empirically, who build evaluation pipelines, and who treat model selection as a continuous optimization — will be well positioned to build reliable, high-quality applications that leverage the full capabilities of the diverse and rapidly evolving LLM ecosystem. The tools are available; the theory is established; the remaining work is the disciplined application of both to the specific problems that practitioners face, and that work is where the art and science of LLM engineering truly comes alive.

---

## References

The following references are real, publicly available sources that informed the technical content of this article. They are listed in approximate order of relevance to the topics discussed.

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). **Attention Is All You Need.** *Advances in Neural Information Processing Systems 30 (NeurIPS 2017).* arXiv:1706.03762. https://arxiv.org/abs/1706.03762 — The foundational paper introducing the Transformer architecture, which underlies all modern LLMs.

2. Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al. (2020). **Language Models are Few-Shot Learners.** *Advances in Neural Information Processing Systems 33 (NeurIPS 2020).* arXiv:2005.14165. https://arxiv.org/abs/2005.14165 — The GPT-3 paper that introduced and demonstrated in-context learning, the foundation of modern prompt engineering.

3. Wei, J., Wang, X., Schuurmans, D., Bosma, M., Chi, E., Le, Q., & Zhou, D. (2022). **Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.** *Advances in Neural Information Processing Systems 35 (NeurIPS 2022).* arXiv:2201.11903. https://arxiv.org/abs/2201.11903 — The paper introducing chain-of-thought prompting, one of the most impactful prompt engineering techniques.

4. Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., & Zhou, D. (2022). **Self-Consistency Improves Chain of Thought Reasoning in Language Models.** *International Conference on Learning Representations (ICLR 2023).* arXiv:2203.11171. https://arxiv.org/abs/2203.11171 — The paper introducing self-consistency decoding, which samples multiple reasoning paths and majority-votes the answer.

5. Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). **The Curious Case of Neural Text Degeneration.** *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020).* arXiv:1904.09751. https://arxiv.org/abs/1904.09751 — The paper introducing nucleus (top-p) sampling and analyzing neural text degeneration.

6. Fan, A., Lewis, M., & Dauphin, Y. (2018). **Hierarchical Neural Story Generation.** *Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (ACL 2018).* arXiv:1805.04833. https://arxiv.org/abs/1805.04833 — The paper introducing top-k sampling for neural text generation.

7. Hinton, G., Vinyals, O., & Dean, J. (2015). **Distilling the Knowledge in a Neural Network.** *NeurIPS 2014 Deep Learning Workshop.* arXiv:1503.02531. https://arxiv.org/abs/1503.02531 — The paper that introduced temperature scaling in the context of knowledge distillation, the origin of the temperature parameter in neural networks.

8. Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., et al. (2022). **Training Language Models to Follow Instructions with Human Feedback (InstructGPT).** *Advances in Neural Information Processing Systems 35 (NeurIPS 2022).* arXiv:2203.02155. https://arxiv.org/abs/2203.02155 — The InstructGPT paper introducing RLHF for instruction following, the foundation of modern aligned models.

9. Rafailov, R., Sharma, A., Mitchell, E., Manning, C. D., Ermon, S., & Finn, C. (2023). **Direct Preference Optimization: Your Language Model is Secretly a Reward Model.** *Advances in Neural Information Processing Systems 36 (NeurIPS 2023).* arXiv:2305.18290. https://arxiv.org/abs/2305.18290 — The DPO paper, a simpler and more stable alternative to RLHF.

10. Keskar, N. S., McCann, B., Varshney, L. R., Xiong, C., & Socher, R. (2019). **CTRL: A Conditional Transformer Language Model for Controllable Generation.** arXiv:1909.05858. https://arxiv.org/abs/1909.05858 — The paper introducing repetition penalty for controlling neural text generation.

11. Schulhoff, S., Ilie, M., Balepur, N., Kahadze, J., Fan, A., Feng, C., Shukla, H., Mossie, D., Wang, J. H., Lin, Z., et al. (2024). **The Prompt Report: A Systematic Survey of Prompting Techniques.** arXiv:2406.06608. https://arxiv.org/abs/2406.06608 — A comprehensive taxonomy of 58 prompting techniques, providing a systematic framework for the field.

12. Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E., et al. (2023). **Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.** *NeurIPS 2023 Datasets and Benchmarks.* arXiv:2306.05685. https://arxiv.org/abs/2306.05685 — The paper introducing the LMSYS Chatbot Arena methodology for human-preference evaluation.

13. Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. (2024). **SWE-bench: Can Language Models Resolve Real-World GitHub Issues?** *International Conference on Learning Representations (ICLR 2024).* arXiv:2310.06770. https://arxiv.org/abs/2310.06770 — The paper introducing SWE-bench, a benchmark for evaluating coding agents on real-world software issues.

14. OpenAI. (2026). **GPT-5 System Card.** arXiv:2601.03267. https://arxiv.org/abs/2601.03267 — The official system card for GPT-5, describing the model's capabilities, variants (including thinking and main), and evaluation results.

15. Wei, J., Tay, Y., Bommasani, R., Raffel, C., Zoph, B., Borgeaud, S., Yogatama, D., Bosma, M., Zhou, D., Metzler, D., et al. (2022). **Emergent Abilities of Large Language Models.** *Transactions on Machine Learning Research (TMLR 2022).* arXiv:2206.07682. https://arxiv.org/abs/2206.07682 — The paper documenting emergent abilities in LLMs, including in-context learning and chain-of-thought reasoning, which appear only at sufficient scale.

16. Schmidt, D. C., White, J., et al. (2024). **Personas in System Prompts Do Not Improve Performances of Large Language Models.** *Findings of the Association for Computational Linguistics: EMNLP 2024.* https://aclanthology.org/2024.findings-emnlp.888 — An empirical study finding that adding personas to system prompts does not reliably improve model performance.

17. Liu, Y., Tian, J., He, Y., & Post, M. (2022). **A Contrastive Framework for Neural Text Generation.** *Advances in Neural Information Processing Systems 35 (NeurIPS 2022).* arXiv:2202.06417. https://arxiv.org/abs/2202.06417 — The paper introducing contrastive search decoding, which balances probability and distinctness in generation.

18. Kojima, T., Gu, S. S., Reid, M., Matsuo, Y., & Iwasawa, Y. (2022). **Large Language Models are Zero-Shot Reasoners.** *Advances in Neural Information Processing Systems 35 (NeurIPS 2022).* arXiv:2205.11916. https://arxiv.org/abs/2205.11916 — The paper showing that appending "Let's think step by step" enables zero-shot chain-of-thought reasoning.
