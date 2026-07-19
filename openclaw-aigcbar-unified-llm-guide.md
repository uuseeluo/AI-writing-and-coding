# Orchestrating Frontier LLMs Inside OpenClaw: A Theoretical and Practical Guide to Wiring AIGC Bar as a Unified Model Provider

> **Registration Portal**: [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F) — a unified OpenAI-compatible API relay station that exposes dozens of frontier large language models through a single endpoint, including the GPT-5.6 series, Grok 4.5, GLM-5.2, and Kimi K2.6, alongside Claude, Gemini, DeepSeek, and many open-source backbones. This article shows, step by step and with full theoretical grounding, how to register this relay as a custom provider inside OpenClaw so that every agent session can transparently route through any of those models.

## Abstract

OpenClaw is a personal AI assistant built around a gateway, a per-session agent loop, and a pluggable model-provider layer that accepts any OpenAI-compatible HTTP endpoint. While the platform ships with bundled connectors for the major first-party providers, its most powerful configuration pattern is the custom provider: a user-defined entry under `models.providers` that points at an arbitrary base URL, carries an API key, and allowlists a set of model identifiers. This article provides a theoretically rigorous, end-to-end treatment of how to use that mechanism to integrate the AIGC Bar relay — a single endpoint that aggregates the GPT-5.6 series, Grok 4.5, GLM-5.2, Kimi K2.6, and dozens of other frontier models — into an OpenClaw deployment. We begin from the mathematical foundations of autoregressive language modeling and the Transformer attention mechanism, proceed through the architecture of the OpenClaw agent loop and the OpenAI-compatible API contract, and arrive at concrete configuration files, command-line invocations, and operational patterns for multi-model orchestration. Throughout, we ground the discussion in the peer-reviewed literature — from the original Transformer paper (Vaswani et al., 2017) through ReAct (Yao et al., 2023), Chain-of-Thought prompting (Wei et al., 2022), Toolformer (Schick et al., 2023), and the SWE-bench evaluation suite (Jimenez et al., 2024) — so that the practitioner understands not only *what* each configuration knob does, but *why* it exists and *how* it interacts with the underlying model behavior. The result is a guide that turns OpenClaw from a single-model CLI into a multi-model orchestration platform, with the AIGC Bar relay as its unified backend.

**Keywords**: OpenClaw, AIGC Bar, Large Language Models, Agent Loop, ReAct, Chain-of-Thought, Model Context Protocol, OpenAI-Compatible API, Multi-Model Orchestration, Custom Provider

## Who Should Read This Article

This article is written for several overlapping audiences. The first is the **developer or power user** who has installed OpenClaw, run a few sessions against a single first-party provider, and now wants to unlock the full multi-model surface area that the platform's custom-provider mechanism makes available. The second is the **ML practitioner or researcher** who uses CLI-based AI agents as components in larger workflows — retrieval-augmented generation pipelines, agentic coding harnesses, evaluation suites — and who needs a rigorous understanding of how the agent loop, the context window, and the model's reasoning behavior interact to determine end-to-end performance. The third is the **technical decision-maker** who must choose which models to depend on, how to budget for them, and how to architect agent systems that remain robust as the underlying model landscape evolves. While the article is self-contained and does not assume prior knowledge of Transformer internals, readers with a background in linear algebra, probability, and basic command-line usage will get the most out of the theoretical sections. The practical sections — configuration files, CLI commands, and operational patterns — are accessible to anyone who has edited a JSON file and run a terminal command. A reader who works through the entire article will come away with a working knowledge of how OpenClaw's provider layer is architected, how the AIGC Bar relay fits into it, how to configure and operate the integration, and how to reason about the tradeoffs among the dozens of models that the integration exposes.

## Table of Contents

1. From Language Models to Agentic Assistants: A Brief History
2. The Transformer Foundation: Attention, Position, and Scale
3. The OpenClaw Architecture: Gateway, Agent Loop, and Provider Layer
4. The AIGC Bar Relay: A Unified Endpoint for Dozens of Models
5. Wiring AIGC Bar into OpenClaw: Configuration and Authentication
6. The Agent Loop in Practice: Tool Use, Streaming, and Session Memory
7. Multi-Model Orchestration: Routing, Fallbacks, and Cost Control
8. Evaluation, Reliability, and the Road Ahead

---


# 1 From Language Models to Agentic Assistants: A Brief History

## 1.1 The Autoregressive Paradigm

Every modern large language model, from the smallest open-source release to the largest frontier system, is at its core an autoregressive sequence predictor. Given a sequence of tokens $x_{1}, x_{2}, \ldots, x_{t}$, the model computes a conditional probability distribution over the next token $x_{t+1}$, and generation proceeds by repeatedly sampling from this distribution and appending the result to the context. Formally, the joint probability of a sequence factorizes as

$$P(x_{1}, \ldots, x_{T}) = \prod_{t=1}^{T} P(x_{t} \mid x_{1}, \ldots, x_{t-1}; \theta)$$

where $\theta$ denotes the model parameters. This factorization is the single most important architectural fact about contemporary language models: it is what makes generation tractable (each step depends only on the prefix, not on future tokens), and it is what makes training tractable (the log-likelihood objective decomposes over positions and can be optimized with gradient descent on a single forward pass per sequence). The autoregressive objective is also what gives these models their characteristic strengths and weaknesses: they are extraordinarily good at continuing patterns (because that is literally what they are trained to do) but have no native notion of planning, backtracking, or tool use — those capabilities must be layered on top through prompting, fine-tuning, and external scaffolding.

The training objective itself is a simple cross-entropy loss over the vocabulary. For a training corpus $\mathcal{D}$, the loss is

$$\mathcal{L}(\theta) = -\mathbb{E}_{x \sim \mathcal{D}} \left[ \sum_{t=1}^{T} \log P(x_{t} \mid x_{<t}; \theta) \right]$$

Minimizing this loss over a sufficiently large and diverse corpus, with a sufficiently large model, produces a system that captures a remarkable amount of the statistical structure of human language — grammar, factual associations, reasoning patterns, and even elements of style. The empirical observation that drove the LLM revolution is that this single objective, scaled up, produces capabilities that were not explicitly trained for: the so-called emergent abilities documented by Wei et al. (2022), including in-context learning, chain-of-thought reasoning, and instruction following, all arise from the autoregressive objective applied at sufficient scale rather than from any task-specific architectural innovation.

## 1.2 Scaling Laws and the Compute-Optimal Frontier

The decision to scale up the autoregressive objective was not arbitrary; it was driven by the scaling laws established by Kaplan et al. (2020) and refined by Hoffmann et al. (2022). Kaplan et al. showed that the test loss of a Transformer language model follows a power-law relationship with three factors: the model size $N$ (number of parameters), the dataset size $D$ (number of tokens), and the amount of compute $C$ used for training. The relationship takes the form

$$L(N, D, C) = \left( \frac{N_{c}}{N} \right)^{\alpha_{N}} + \left( \frac{D_{c}}{D} \right)^{\alpha_{D}} + L_{\infty}$$

where $N_{c}$, $D_{c}$, and $L_{\infty}$ are constants and the exponents $\alpha_{N} \approx 0.076$ and $\alpha_{D} \approx 0.095$ describe how rapidly loss decreases with each factor. The practical implication is that, holding compute fixed, there is an optimal allocation between model size and dataset size: too large a model trained on too little data will overfit, while too small a model trained on too much data will underfit. Hoffmann et al. revised the original Kaplan estimates and showed that the compute-optimal allocation is roughly 20 tokens per parameter — a ratio now known as the Chinchilla scaling law, after the model used to demonstrate it.

For the OpenClaw user, the scaling laws matter because they explain why different models in the AIGC Bar catalog behave so differently. A 70-billion-parameter dense model and a 600-billion-parameter mixture-of-experts model are not just "bigger and smaller versions of the same thing"; they sit at different points on the scaling curve, were trained with different compute budgets, and exhibit qualitatively different behavior on reasoning, coding, and long-context tasks. The ability to switch between them through a single configuration change — which is what the AIGC Bar integration provides — is what allows the practitioner to match the model to the task rather than forcing a single model to serve every workload.

## 1.3 Instruction Tuning and Alignment

A raw autoregressive language model, no matter how large, is not directly useful as an assistant: it predicts the next token in a document distribution, which is not the same as following instructions helpfully and safely. The alignment layer that bridges this gap was formalized by Ouyang et al. (2022) in the InstructGPT paper, which introduced the three-stage pipeline of supervised fine-tuning, reward model training, and reinforcement learning from human feedback. The RLHF objective augments the standard language modeling loss with a reward signal and a Kullback-Leibler divergence penalty that keeps the aligned model close to the supervised fine-tuned initialization:

$$\max_{\pi_{\theta}} \; \mathbb{E}_{x \sim \mathcal{D}, \, y \sim \pi_{\theta}(\cdot \mid x)} \left[ r_{\phi}(x, y) - \beta \, \mathrm{KL}\!\left(\pi_{\theta}(\cdot \mid x) \,\|\, \pi_{\mathrm{SFT}}(\cdot \mid x)\right) \right]$$

where $r_{\phi}$ is the learned reward model, $\pi_{\theta}$ is the policy being optimized, $\pi_{\mathrm{SFT}}$ is the supervised fine-tuned reference, and $\beta$ controls the strength of the KL constraint. This formulation, or close variants of it, underlies virtually every aligned frontier model in production today, including the GPT-5.6 series, Claude, GLM-5.2, and Kimi K2.6. Understanding this alignment layer is essential for practitioners because it explains both the strengths of modern models (their ability to follow instructions, refuse harmful requests, and produce structured outputs) and their characteristic failure modes (reward hacking, sycophancy, and the occasional refusal of benign requests).

A more recent alternative is Direct Preference Optimization (Rafailov et al., 2023), which reformulates the alignment problem as a simpler supervised learning objective that implicitly optimizes the same reward function without an explicit reward model or RL loop. The DPO loss is

$$\mathcal{L}_{\mathrm{DPO}}(\pi_{\theta}; \pi_{\mathrm{ref}}) = -\mathbb{E}_{(x, y_{w}, y_{l})} \left[ \log \sigma\!\left( \beta \log \frac{\pi_{\theta}(y_{w} \mid x)}{\pi_{\mathrm{ref}}(y_{w} \mid x)} - \beta \log \frac{\pi_{\theta}(y_{l} \mid x)}{\pi_{\mathrm{ref}}(y_{l} \mid x)} \right) \right]$$

where $y_{w}$ and $y_{l}$ are the preferred and dispreferred responses for a given prompt $x$. The practical consequence for the OpenClaw user is that different model families exhibit subtly different behavioral profiles — models aligned primarily with RLHF tend to be more conservative, while models aligned with DPO or constitutional methods may handle edge cases more gracefully — and the ability to test multiple models on the same agent workload is the most reliable way to identify the alignment profile that best fits a given application.

## 1.4 From Chatbots to Agents: The ReAct Loop

The transition from aligned chatbots to autonomous agents was catalyzed by the ReAct framework (Yao et al., 2023), which showed that interleaving reasoning traces and tool actions in a single generation loop dramatically improves performance on knowledge-intensive and decision-making tasks. In ReAct, the model generates a thought (a natural-language reasoning step), then an action (a tool call), then observes the tool's output, and repeats until the task is complete. The generic trajectory takes the form

$$\text{Thought}_{1} \rightarrow \text{Action}_{1} \rightarrow \text{Observation}_{1} \rightarrow \text{Thought}_{2} \rightarrow \text{Action}_{2} \rightarrow \text{Observation}_{2} \rightarrow \cdots \rightarrow \text{Answer}$$

This interleaving addresses two failure modes that plague pure-reasoning and pure-acting approaches. Pure chain-of-thought reasoning (Wei et al., 2022), while effective on self-contained problems, tends to hallucinate when the reasoning requires external facts that the model does not know. Pure acting, where the model calls tools without first reasoning about which tool to call and why, tends to make poorly chosen calls and propagate errors. By interleaving the two, ReAct grounds each reasoning step in observed evidence and informs each action with explicit reasoning, which empirically reduces both hallucination and error propagation.

The OpenClaw agent loop, which we examine in detail in Chapter 3, is a production-grade implementation of this ReAct pattern. Each turn of the loop consists of context assembly (gathering the system prompt, conversation history, and tool definitions), model inference (calling the configured provider), tool execution (running any tool calls the model emitted), and result integration (appending tool outputs to the context for the next turn). The choice of model — which the AIGC Bar integration makes trivially reconfigurable — has a first-order effect on the quality of each step: a stronger reasoning model produces better thoughts and better-chosen actions, while a faster model produces more responsive turns. The ability to mix and match these properties across a single agent session is one of the primary motivations for integrating a multi-model relay.

## 1.5 The Tool-Use Revolution and the Modern Agent Stack

The ReAct paper was followed by a rapid succession of innovations that collectively defined the modern agent stack. Toolformer (Schick et al., 2023) demonstrated that models could be fine-tuned to call tools autonomously, learning to insert tool-call tokens into their generations without explicit prompting. Chain-of-Thought prompting (Wei et al., 2022) showed that eliciting step-by-step reasoning through few-shot examples improved performance on arithmetic, commonsense, and symbolic tasks. Tree of Thoughts (Yao et al., 2023) generalized chain-of-thought into a branching search procedure that explores multiple reasoning paths and backtracks from dead ends. Reflexion (Shinn et al., 2023) introduced verbal reinforcement learning, where an agent maintains a textual memory of past failures and uses it to improve subsequent attempts without updating model weights.

These techniques are not merely academic curiosities; they are the algorithmic substrate on which OpenClaw and similar platforms are built. The agent loop implements ReAct; the system prompt and tool definitions implement a form of in-context Toolformer; the session memory and compaction mechanisms implement a bounded version of Reflexion's verbal memory. Understanding this lineage is essential for the practitioner because it explains why the configuration knobs exist: the model choice affects reasoning quality (chain-of-thought), the tool definitions affect action quality (Toolformer), the session length affects memory (Reflexion), and the context window size affects how all of these interact. The following timeline diagram summarizes the key milestones.

```mermaid
timeline
    title From Transformers to Autonomous Agents
    2017 : Transformer architecture (Vaswani et al.)
    2020 : GPT-3 and in-context learning
         : Scaling laws (Kaplan et al.)
    2022 : Chain-of-Thought prompting (Wei et al.)
         : InstructGPT and RLHF (Ouyang et al.)
         : Emergent abilities (Wei et al.)
    2023 : ReAct reasoning+acting (Yao et al.)
         : Toolformer (Schick et al.)
         : Tree of Thoughts (Yao et al.)
         : Reflexion (Shinn et al.)
         : DPO (Rafailov et al.)
    2024 : SWE-bench coding agents (Jimenez et al.)
         : Model Context Protocol
    2025-2026 : OpenClaw multi-provider agent platform
              : AIGC Bar unified relay
```

The convergence of these threads — scaling, alignment, reasoning, and tool use — is what makes platforms like OpenClaw possible, and it is what makes a unified model relay like AIGC Bar valuable: the practitioner needs access to many models because no single model is optimal across all of the capabilities that the modern agent stack requires.

---


# 2 The Transformer Foundation: Attention, Position, and Scale

## 2.1 Scaled Dot-Product Attention

The Transformer architecture, introduced by Vaswani et al. (2017), replaced the recurrent and convolutional layers that dominated sequence modeling with a purely attention-based mechanism. The core operation is scaled dot-product attention, which computes a weighted average of value vectors where the weights are determined by the similarity between query and key vectors:

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_{k}}}\right) V$$

Here $Q$, $K$, and $V$ are matrices whose rows are the query, key, and value vectors for each position in the sequence, and $d_{k}$ is the dimensionality of the query and key vectors. The scaling factor $\sqrt{d_{k}}$ prevents the dot products from growing large in magnitude as $d_{k}$ increases, which would push the softmax into regions of vanishing gradients. The softmax operation normalizes the attention weights so that they sum to one across the key positions, producing a convex combination of the value vectors.

The attention mechanism has a property that is central to its power and to its computational cost: it is dense. Every query attends to every key, so the attention matrix has size $n \times n$ for a sequence of length $n$, and computing it requires $O(n^{2} d_{k})$ operations. This quadratic scaling in sequence length is the fundamental reason that long-context models are expensive to run, and it motivates the architectural innovations (grouped-query attention, sparse attention, sliding-window attention) that have appeared in subsequent models. For the OpenClaw user, the practical consequence is that sessions with very long conversation histories or very large tool outputs consume proportionally more compute and thus more time and money — a fact that the session compaction mechanism (Chapter 6) is designed to mitigate.

## 2.2 Multi-Head Attention and the Residual Stream

A single attention operation captures one pattern of relationships among positions. To allow the model to attend to multiple different relationships simultaneously, the Transformer uses multi-head attention, which runs several attention operations in parallel and concatenates their outputs:

$$\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head}_{1}, \ldots, \mathrm{head}_{h}) W^{O}$$

$$\mathrm{head}_{i} = \mathrm{Attention}(Q W_{i}^{Q}, K W_{i}^{K}, V W_{i}^{V})$$

Each head learns its own projection matrices $W_{i}^{Q}$, $W_{i}^{K}$, $W_{i}^{V}$, and the output projection $W^{O}$ mixes the heads' outputs back into the model's hidden dimension. The number of heads $h$ is a hyperparameter: more heads allow the model to capture more diverse relationships but increase the parameter count and computation. Modern frontier models typically use between 32 and 128 attention heads, with the hidden dimension divided among them so that each head operates on a $d_{k} = d_{\mathrm{model}} / h$ dimensional subspace.

A crucial architectural detail is the residual stream: each layer's output is added to its input (the residual connection), and layer normalization is applied either before or after the sublayer. The residual stream means that information can flow directly from early layers to late layers, which is essential for training deep networks and for the model's ability to maintain long-range dependencies. The following diagram shows the data flow within a single Transformer decoder block, which is the building block of all autoregressive language models.

```mermaid
flowchart TD
    subgraph Block["Transformer Decoder Block"]
        IN["Input hidden state h_l"] --> LN1["LayerNorm / RMSNorm"]
        LN1 --> MHA["Multi-Head Self-Attention<br/>causal mask"]
        MHA --> DROP1["Dropout"]
        DROP1 --> ADD1["+"]
        IN --> ADD1
        ADD1 --> LN2["LayerNorm / RMSNorm"]
        LN2 --> FFN["Feed-Forward Network<br/>SwiGLU / GELU"]
        FFN --> DROP2["Dropout"]
        DROP2 --> ADD2["+"]
        ADD1 --> ADD2
        ADD2 --> OUT["Output hidden state h_{l+1}"]
    end
    style MHA fill:#e1f5fe
    style FFN fill:#fff3e0
```

The residual stream has a useful interpretive consequence: it allows researchers to decompose a model's behavior into the contributions of individual layers and heads through techniques such as activation patching and logit lens. For the OpenClaw user, this architectural detail is mostly invisible, but it underpins the model's ability to perform in-context learning, follow multi-step instructions, and maintain coherence over long agent sessions — all of which are capabilities that the models accessible through AIGC Bar are evaluated on.

## 2.3 Positional Encoding: From Sinusoidal to Rotary

The attention operation is permutation-equivariant: it does not, by itself, know the order of the tokens in the sequence. To give the model access to positional information, the original Transformer added a positional encoding to the token embeddings. The sinusoidal encoding used position-dependent sine and cosine functions of different frequencies, but subsequent models have adopted learned positional embeddings and, most importantly, rotary position embeddings (RoPE, Su et al., 2021), which have become the dominant scheme in modern open-source and frontier models.

RoPE encodes position by rotating the query and key vectors in a two-dimensional subspace, with the rotation angle proportional to the position. For a query vector at position $m$ and a key vector at position $n$, the attention dot product depends only on the relative position $m - n$, which gives RoPE its desirable length-generalization properties. The rotation is applied pairwise to the dimensions of the query and key vectors:

$$\begin{pmatrix} q'_{m} \\ q'_{m+1} \end{pmatrix} = \begin{pmatrix} \cos m\theta_{i} & -\sin m\theta_{i} \\ \sin m\theta_{i} & \cos m\theta_{i} \end{pmatrix} \begin{pmatrix} q_{m} \\ q_{m+1} \end{pmatrix}$$

where $\theta_{i}$ is a frequency that varies across dimension pairs. The key property is that the dot product between a rotated query and a rotated key depends only on their relative position, not their absolute positions, which means that a model trained on sequences of length $L$ can often generalize to sequences longer than $L$ — a property that is essential for long-context applications. The models in the AIGC Bar catalog that support context windows of 128K, 400K, or even 2M tokens all rely on RoPE (often with a modified base frequency, a technique known as RoPE scaling or "YaRN") to achieve this generalization.

## 2.4 Mixture-of-Experts and Sparse Activation

As model sizes grew beyond a few hundred billion parameters, the dense architecture — in which every parameter is active for every token — became prohibitively expensive to train and serve. The Mixture-of-Experts (MoE) architecture, pioneered by Shazeer et al. (2017) in the Sparsely-Gated MoE layer and popularized at scale by the Switch Transformers (Fedus et al., 2022), addresses this by replacing the single feed-forward network in each Transformer block with a set of expert networks, of which only a small subset is activated for each token. A learned gating function routes each token to the top-$k$ experts based on the token's representation:

$$y = \sum_{i=1}^{E} g_{i}(x) \cdot f_{i}(x)$$

$$g_{i}(x) = \mathrm{softmax}\!\left((x \cdot W_{g})_{i}\right) \cdot \mathbb{1}[\text{top-}k\text{-selected}]$$

where $E$ is the total number of experts, $f_{i}$ is the $i$-th expert's feed-forward network, and $g_{i}$ is the gating weight (zero for non-selected experts). The practical effect is that a model with, say, 600 billion total parameters may activate only 60 billion per token, giving it the inference cost of a 60-billion dense model with the quality of a much larger one. Several models in the AIGC Bar catalog — including GLM-5.2, Kimi K2.6, and DeepSeek V3 — use MoE architectures, and understanding this is essential for interpreting their pricing and latency: an MoE model is not simply "a bigger model that costs more," but rather a model whose cost per token is closer to its active parameter count than to its total parameter count.

The routing decision also has implications for model behavior that the practitioner should be aware of. Because different experts specialize in different patterns (some may handle code, others mathematics, others natural language), the model's effective capability can vary depending on which experts a given token is routed to. This is usually invisible to the user, but it can manifest as surprising sensitivity to prompt phrasing: two semantically equivalent prompts that route tokens to different experts may produce noticeably different outputs. The ability to compare an MoE model against a dense model on the same workload — which the AIGC Bar integration makes trivial — is the most reliable way to detect and diagnose such effects.

## 2.5 The Feed-Forward Network and Activation Functions

The feed-forward network (FFN) in each Transformer block consists of two linear transformations with a non-linear activation in between. The original Transformer used the ReLU activation, but subsequent models have adopted smoother alternatives. The GELU activation, $\mathrm{GELU}(x) = x \cdot \Phi(x)$ where $\Phi$ is the standard normal CDF, became the default in BERT and GPT-2. More recent models, particularly the Llama and GLM families, have adopted the SwiGLU activation, which combines a gating mechanism with the GLU formulation:

$$\mathrm{SwiGLU}(x, W, V) = \mathrm{Swish}(xW) \otimes (xV)$$

where $\mathrm{Swish}(x) = x \cdot \sigma(\beta x)$ is the Swish activation and $\otimes$ denotes element-wise multiplication. The gating mechanism allows the network to dynamically suppress or amplify features based on the input, which empirically improves quality at a given parameter count. The cost is an additional weight matrix, which increases the FFN's parameter count by 50% for the same hidden dimension — a tradeoff that has proven favorable in practice and is now standard in most frontier models.

## 2.6 The Tokenizer: Bridging Text and Tokens

The tokenizer is the often-overlooked component that sits between human-readable text and the integer token IDs that the model actually processes. Modern tokenizers are based on byte-pair encoding (BPE) or its variants (SentencePiece, Unigram), which learn a vocabulary of subword units by iteratively merging the most frequent adjacent pairs in a training corpus. The vocabulary size is a hyperparameter: larger vocabularies allow more text to be represented in fewer tokens (reducing sequence length and thus compute), but increase the embedding matrix size and the output projection. Typical vocabulary sizes range from 30,000 to 200,000 tokens, with frontier models tending toward the upper end.

The tokenizer has practical consequences for the OpenClaw user that go beyond the simple observation that tokens cost money. First, the token-to-character ratio varies by language and by tokenizer: English text is roughly 4 characters per token with most tokenizers, but Chinese text may be 1.5 to 3 characters per token depending on whether the tokenizer was trained with significant Chinese data. The GLM and Kimi tokenizers, optimized for bilingual English-Chinese models, are notably more efficient on Chinese than tokenizers trained primarily on English. This means that a Chinese-language agent workload will consume fewer tokens (and thus cost less) on GLM-5.2 or Kimi K2.6 than on a model with an English-centric tokenizer. Second, code and structured data have their own tokenization characteristics, and models with tokenizers trained on significant code corpora handle these formats more efficiently. Third, the tokenizer determines how the model handles edge cases: rare characters, emoji, and formatting whitespace may tokenize in surprising ways, and understanding the tokenizer's behavior is essential for debugging issues with prompt formatting and tool-call parsing.

The following table summarizes the key architectural parameters of several representative models available through the AIGC Bar relay, illustrating the diversity of design choices that the practitioner can select among.

| Model Family | Architecture | Total Params | Active Params (MoE) | Context Window | Positional Encoding | Activation |
|---|---|---|---|---|---|---|
| GPT-5.6 series | Dense + reasoning head | undisclosed | n/a (dense) | up to 400K | RoPE (variant) | SwiGLU |
| Grok 4.5 | Dense + reasoning | undisclosed | n/a (dense) | 256K | RoPE | SwiGLU |
| GLM-5.2 | Mixture-of-Experts | ~355B | ~32B | 128K-200K | RoPE | SwiGLU |
| Kimi K2.6 | Mixture-of-Experts | ~1T | ~32B | 256K | RoPE | SwiGLU |
| Claude (Sonnet/Opus) | Dense | undisclosed | n/a (dense) | 200K | proprietary | SwiGLU |
| DeepSeek V3 | Mixture-of-Experts | ~671B | ~37B | 128K | RoPE (YaRN) | SwiGLU |

This diversity is precisely what makes a unified relay valuable: rather than committing to a single architecture, the OpenClaw user can route different agent sessions — or even different turns within a session — to the architecture that best fits the workload.

---


# 3 The OpenClaw Architecture: Gateway, Agent Loop, and Provider Layer

## 3.1 The Three-Plane Architecture

OpenClaw is organized around three logical planes that separate concerns and enable independent evolution. The **gateway plane** is the persistent process that owns the configuration, manages authentication, and brokers communication between the user-facing interfaces (CLI, web chat, voice) and the model providers. The **agent plane** is the per-session runtime that executes the agent loop: it assembles context, calls the model, executes tools, and integrates results. The **provider plane** is the pluggable layer that translates OpenClaw's internal request format into the HTTP protocol expected by each upstream model API, and that translates the upstream response back into OpenClaw's internal format. This separation is what allows OpenClaw to support first-party providers (OpenAI, Anthropic, Google) and custom OpenAI-compatible providers (such as AIGC Bar) through a uniform interface.

The gateway is the component that the user installs and runs; it is the long-lived process that persists across agent sessions. It reads its configuration from a JSON5 file at `~/.openclaw/openclaw.json` (the exact path can be overridden), which contains the provider definitions, authentication profiles, tool configurations, and agent defaults. The gateway exposes a local API that the CLI and other interfaces connect to, and it manages the lifecycle of agent sessions — creating them, persisting their state, and pruning or compacting them when they grow too long. The following diagram shows the high-level architecture and the relationships among the three planes.

```mermaid
flowchart LR
    subgraph Interfaces["User Interfaces"]
        CLI["CLI<br/>(openclaw command)"]
        WEB["Web Chat"]
        VOICE["Voice / Push-to-Talk"]
    end
    subgraph Gateway["Gateway Plane (persistent)"]
        CONFIG["openclaw.json<br/>config + auth profiles"]
        ROUTER["Request Router"]
        SESSMGR["Session Manager"]
        AUTHMGR["Auth Manager"]
    end
    subgraph Agent["Agent Plane (per-session)"]
        LOOP["Agent Loop"]
        CTX["Context Assembler"]
        TOOLS["Tool Executor"]
        MEM["Session Memory"]
    end
    subgraph Provider["Provider Plane (pluggable)"]
        P1["OpenAI connector"]
        P2["Anthropic connector"]
        P3["Gemini connector"]
        P4["Custom: AIGC Bar<br/>(models.providers)"]
    end
    CLI --> ROUTER
    WEB --> ROUTER
    VOICE --> ROUTER
    ROUTER --> SESSMGR
    SESSMGR --> LOOP
    CONFIG --> AUTHMGR
    AUTHMGR --> LOOP
    LOOP --> CTX
    LOOP --> TOOLS
    LOOP --> MEM
    LOOP --> P4
    P4 --> UP["Upstream: api.aigc.bar"]
    P1 --> UP1["api.openai.com"]
    P2 --> UP2["api.anthropic.com"]
    P3 --> UP3["generativelanguage.googleapis.com"]
    style P4 fill:#e8f5e9
    style UP fill:#e8f5e9
```

The diagram highlights the position of the AIGC Bar custom provider: it sits in the provider plane alongside the bundled connectors, and it is selected by the agent loop when the session's configured model routes to it. From the agent loop's perspective, there is no difference between a bundled connector and a custom provider — both implement the same internal interface, and both translate between OpenClaw's request format and the upstream HTTP protocol. This uniformity is what makes the custom-provider mechanism so powerful: any OpenAI-compatible endpoint can be integrated with the same configuration pattern, regardless of which models it serves.

## 3.2 The Agent Loop: A ReAct Implementation

The agent loop is the heart of OpenClaw, and it is a direct implementation of the ReAct pattern described in Chapter 1. Each turn of the loop consists of four phases, executed serially within a session:

1. **Intake**: The user's message (or the continuation of an autonomous task) is received and added to the session's conversation history.
2. **Context assembly**: The system prompt, the conversation history (possibly compacted), the tool definitions, and any injected context (file contents, web search results, MCP server outputs) are assembled into the model's input. This is where the context window budget is enforced: if the assembled context exceeds the model's limit, compaction is triggered to summarize older turns.
3. **Model inference**: The assembled context is sent to the configured provider, which returns a completion that may contain text, tool calls, or both. Streaming is used so that the user sees partial output as it is generated.
4. **Tool execution**: Any tool calls in the model's response are executed — file reads, shell commands, web searches, MCP tool invocations — and their outputs are appended to the conversation history as observation messages. The loop then returns to phase 2 for the next turn, unless the model's response contained no tool calls, in which case the turn is complete.

The loop continues until the model emits a response with no tool calls (indicating that it considers the task complete) or until a turn limit is reached (a safety mechanism to prevent runaway loops). The following sequence diagram shows a typical two-turn interaction in which the model reads a file and then answers a question about it.

```mermaid
sequenceDiagram
    participant U as User
    participant L as Agent Loop
    participant C as Context Assembler
    participant P as Provider (AIGC Bar)
    participant T as Tool Executor
    participant FS as Filesystem

    U->>L: "Summarize the config in openclaw.json"
    L->>C: assemble(system + history + tools)
    C-->>L: assembled context
    L->>P: chat.completions.create(model, messages, tools)
    P-->>L: tool_call: read_file("openclaw.json")
    L->>T: execute read_file
    T->>FS: open ~/.openclaw/openclaw.json
    FS-->>T: file contents
    T-->>L: observation (file text)
    L->>C: re-assemble with observation
    C-->>L: updated context
    L->>P: chat.completions.create(model, messages+obs)
    P-->>L: text response (summary)
    L-->>U: streamed summary
```

This diagram illustrates several important properties of the loop. First, the provider is called once per turn, and each call includes the full assembled context — there is no implicit state on the provider side, which is why the context window and compaction mechanisms matter so much. Second, tool execution is synchronous within a turn: the loop waits for each tool to complete before re-assembling the context and calling the model again. Third, the model's response is streamed to the user as it is generated, which provides immediate feedback even when the full turn (including tool execution) takes several seconds. The choice of model — which the AIGC Bar integration makes trivially reconfigurable — affects every phase: a stronger reasoning model produces better tool-call decisions in phase 3, a faster model reduces the latency of each turn, and a model with a larger context window reduces the frequency of compaction in phase 2.

## 3.3 The Provider Plane and the OpenAI-Compatible Contract

The provider plane is where OpenClaw's internal request format meets the heterogeneous world of model APIs. Each provider connector is responsible for two translations: converting OpenClaw's internal request (a list of messages, a model identifier, and a set of parameters) into the HTTP request expected by the upstream API, and converting the upstream response back into OpenClaw's internal format. The bundled connectors handle the idiosyncrasies of each first-party API: the OpenAI connector targets `https://api.openai.com/v1/chat/completions`, the Anthropic connector targets `https://api.anthropic.com/v1/messages` with its different message format, and the Gemini connector targets the Google Generative Language API.

The custom-provider mechanism, which is the one we use to integrate AIGC Bar, takes a different and more uniform approach: it assumes that the upstream API is OpenAI-compatible, meaning that it accepts requests in the OpenAI Chat Completions format and returns responses in the same format. This assumption dramatically simplifies integration, because the OpenAI Chat Completions format has become the de facto standard for LLM APIs — virtually every relay, aggregator, and open-source inference server implements it, and the AIGC Bar relay is no exception. The custom provider is defined by three pieces of information: a base URL (the relay's endpoint), an API key (for authentication), and a list of model identifiers that the relay serves. OpenClaw uses these to construct requests in exactly the same way it would for the bundled OpenAI connector, simply pointing them at a different base URL.

The OpenAI Chat Completions request format is a JSON object with the following structure (simplified):

```json
{
  "model": "gpt-5.6",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain attention."}
  ],
  "temperature": 0.7,
  "max_tokens": 1024,
  "stream": true,
  "tools": [ ... ]
}
```

The response (in non-streaming mode) is a JSON object containing the model's output, token usage counts, and metadata. In streaming mode, the response is a sequence of server-sent events, each containing a delta (a fragment of the output) that the client concatenates to reconstruct the full response. The AIGC Bar relay implements this format faithfully, which is why it can be integrated as a custom provider with no code changes — only configuration.

## 3.4 Sessions, Memory, and Compaction

An OpenClaw session is a persistent conversation between the user and an agent, with an associated context window that grows as the conversation proceeds. The session's state includes the conversation history (the sequence of user, assistant, and tool messages), the active model and provider configuration, and any session-specific settings (tool allowlists, system prompt overrides). Sessions are identified by a session key and can be resumed across CLI invocations, which allows long-running tasks to be paused and continued.

The session's context window is a bounded resource: every model has a maximum context length (ranging from 8K tokens for older models to 2M tokens for the longest-context frontier models), and the assembled context — system prompt, conversation history, tool definitions, tool outputs — must fit within this limit. When the context approaches the limit, OpenClaw triggers compaction, a mechanism that summarizes older turns into a shorter representation to free up context budget. Compaction is a form of the verbal reinforcement learning memory introduced by Reflexion (Shinn et al., 2023), adapted to the practical constraint of finite context windows.

The compaction process works as follows. When the assembled context exceeds a configurable threshold (typically 80-90% of the model's context window), OpenClaw selects a contiguous range of older turns and replaces them with a summary generated by the model itself. The summary preserves the key facts, decisions, and tool outputs from the summarized turns while discarding the verbatim text. The reserve — the portion of the context window held back for the summary and the current turn — is capped so that it cannot consume the entire budget. The following state diagram shows the session lifecycle and the role of compaction.

```mermaid
stateDiagram-v2
    [*] --> Created: new session
    Created --> Active: first message
    Active --> Active: turn (model + tools)
    Active --> NearLimit: context > threshold
    NearLimit --> Compacting: trigger compaction
    Compacting --> Active: summary written
    Compacting --> Pruning: if summary too large
    Pruning --> Active: old turns dropped
    Active --> Idle: task complete
    Idle --> Active: resume
    Active --> Archived: explicit close
    Idle --> Archived: timeout
    Archived --> [*]
```

The choice of model affects compaction in two ways. First, models with larger context windows (such as Kimi K2.6 at 256K tokens or the GPT-5.6 series at 400K tokens) trigger compaction less frequently, which preserves more verbatim history and can improve performance on tasks that require precise recall of earlier turns. Second, the quality of the compaction summary itself depends on the model: a stronger reasoning model produces more accurate and useful summaries, while a weaker model may lose important details. The AIGC Bar integration allows the practitioner to experiment with these tradeoffs by switching models without changing the session structure.

## 3.5 Tools, MCP, and the Extensible Tool Surface

OpenClaw's tool surface is what transforms it from a chat interface into an agent platform. A tool is a function that the model can call during a turn, with a defined input schema and a handler that executes the function and returns a result. OpenClaw ships with a set of built-in tools — file read/write, shell execution, web search, code execution — and supports two extension mechanisms: custom tools defined in the configuration, and tools exposed by external MCP (Model Context Protocol) servers.

The Model Context Protocol is an open standard for exposing tools, resources, and prompts to LLM-based applications. An MCP server is a process that implements the protocol's JSON-RPC interface, advertising a set of tools that the client (in this case, OpenClaw) can discover and invoke. When an MCP server is configured in OpenClaw, its tools are merged into the session's tool surface alongside the built-in tools, and the model can call them as if they were native. This allows OpenClaw to be extended with arbitrary capabilities — database access, API integration, domain-specific computations — without modifying the OpenClaw codebase itself.

The tool-call format in the OpenAI Chat Completions API, which the AIGC Bar relay passes through, is a structured JSON object. When the model decides to call a tool, its response contains a `tool_calls` array, each element of which specifies the tool's name and a JSON object of arguments. The client (OpenClaw) executes the tool and appends a `tool` role message containing the result. The following table summarizes the message roles in the OpenAI-compatible format and their roles in the agent loop.

| Role | Direction | Purpose | Example Content |
|---|---|---|---|
| `system` | Client to model | Sets the agent's persona, constraints, and instructions | "You are a coding assistant. Always read files before editing." |
| `user` | Client to model | The user's input or an injected observation | "Fix the failing test in auth.py" |
| `assistant` | Model to client | The model's text response and/or tool calls | "I'll read the test file first." + `tool_calls: [read_file(...)]` |
| `tool` | Client to model | The result of a tool call | `{"content": "file contents...", "tool_call_id": "..."}` |

This four-role message structure is the substrate on which the entire agent loop is built, and understanding it is essential for debugging agent behavior and for designing effective system prompts. The AIGC Bar relay passes these messages through to the underlying model unchanged, which means that the tool-use behavior of an OpenClaw session routed through AIGC Bar is identical to the behavior when routed through the first-party provider — the relay is transparent to the agent loop.

---


# 4 The AIGC Bar Relay: A Unified Endpoint for Dozens of Models

## 4.1 What Is an API Relay?

An API relay — also called an aggregator, proxy, or gateway — is a service that sits between the client application and one or more upstream model providers, exposing a unified API surface that abstracts away the differences among the upstreams. The relay receives requests from the client, translates them into the format expected by the appropriate upstream, forwards them, receives the responses, translates them back, and returns them to the client. In the process, it can perform a range of value-added functions: authentication management, rate limiting, caching, billing, logging, and protocol normalization. The relay is, in essence, a specialized API gateway designed for the particular characteristics of LLM traffic.

The motivation for using a relay is economic and operational rather than technical. From a purely technical standpoint, an OpenAI-compatible relay adds a layer of indirection that slightly increases latency and introduces a dependency. The benefits that justify this cost are: (1) **cost reduction**, because relays can negotiate bulk pricing with upstream providers or operate in regions with lower costs, and pass the savings to clients; (2) **access simplification**, because a single API key and a single endpoint provide access to dozens of models that would otherwise each require a separate account, key, and integration; (3) **protocol normalization**, because the relay handles the differences among upstream APIs (different message formats, different parameter names, different streaming protocols) and exposes a single uniform interface; and (4) **geographic and network optimization**, because the relay can be located in a region with good connectivity to both the client and the upstream, reducing latency and avoiding network restrictions.

For the OpenClaw user, the relay's value is primarily in access simplification and cost reduction. Without a relay, using the GPT-5.6 series requires an OpenAI account and key, using Grok 4.5 requires an xAI account and key, using GLM-5.2 requires a Zhipu AI account and key, using Kimi K2.6 requires a Moonshot AI account and key, and so on — each with its own billing, its own dashboard, and its own API quirks. With the AIGC Bar relay, all of these models are accessible through a single key and a single endpoint, configured once in OpenClaw's `models.providers` section. The following diagram shows the difference between the direct-access and relay-mediated architectures.

```mermaid
flowchart TB
    subgraph Direct["Without a relay: N accounts, N keys, N integrations"]
        OC1["OpenClaw"] --> OAI["OpenAI API<br/>(GPT-5.6)"]
        OC1 --> XAI["xAI API<br/>(Grok 4.5)"]
        OC1 --> ZHIPU["Zhipu API<br/>(GLM-5.2)"]
        OC1 --> MOON["Moonshot API<br/>(Kimi K2.6)"]
        OC1 --> ANTH["Anthropic API<br/>(Claude)"]
    end
    subgraph Relay["With AIGC Bar: 1 account, 1 key, 1 integration"]
        OC2["OpenClaw"] --> AIGC["AIGC Bar Relay<br/>api.aigc.bar/v1"]
        AIGC --> OAI2["OpenAI"]
        AIGC --> XAI2["xAI"]
        AIGC --> ZHIPU2["Zhipu"]
        AIGC --> MOON2["Moonshot"]
        AIGC --> ANTH2["Anthropic"]
        AIGC --> DS["DeepSeek"]
        AIGC --> GEM["Gemini"]
    end
    style AIGC fill:#e8f5e9
```

The relay-mediated architecture on the right is structurally simpler and operationally easier to manage, which is why it has become the preferred pattern for multi-model OpenClaw deployments.

## 4.2 The AIGC Bar Model Catalog

The AIGC Bar relay exposes a catalog of dozens of models through its single endpoint, spanning the major frontier families and several open-source backbones. The catalog is not static: new models are added as their providers release them, and the relay's role is to make these additions transparently available to clients without requiring any configuration changes on the client side (beyond updating the allowlisted model identifiers, if desired). The following table summarizes the major model families available through the relay and their key characteristics.

| Model Family | Provider | Strengths | Typical Use Case in OpenClaw |
|---|---|---|---|
| GPT-5.6 series | OpenAI | Frontier reasoning, coding, multimodal; thinking and non-thinking variants | Complex agentic tasks, long-horizon planning, code generation |
| Grok 4.5 | xAI | Real-time knowledge, low-latency variants, strong reasoning | Tasks requiring current information, conversational agents |
| GLM-5.2 | Zhipu AI | Bilingual EN-ZH, MoE efficiency, strong coding | Bilingual workloads, cost-sensitive high-volume tasks |
| Kimi K2.6 | Moonshot AI | Ultra-long context (256K+), agentic tool use | Long-document analysis, multi-file codebase tasks |
| Claude (Sonnet/Opus) | Anthropic | Nuanced writing, careful reasoning, strong tool use | Writing-intensive tasks, complex multi-step reasoning |
| Gemini | Google | Multimodal, long context, integrated with Google services | Multimodal tasks, document understanding |
| DeepSeek V3/R1 | DeepSeek | Open-source, strong reasoning, cost-effective | Cost-sensitive reasoning tasks, open-source requirements |
| Open-source (Llama, Qwen, etc.) | Various | Customizable, self-hostable, diverse | Specialized workloads, privacy-sensitive applications |

This diversity is the primary value proposition of the relay: rather than choosing one model family and accepting its compromises, the OpenClaw user can route different sessions — or different turns within a session — to the model that best fits the workload. A coding session might use the GPT-5.6 series for complex refactoring and DeepSeek V3 for routine boilerplate; a research session might use Kimi K2.6 for long-document analysis and Grok 4.5 for current-events lookup; a bilingual session might use GLM-5.2 for Chinese-heavy turns and Claude for English-heavy turns. The relay makes all of these routing decisions a matter of configuration rather than integration.

## 4.3 The OpenAI-Compatible Contract, Revisited

The AIGC Bar relay implements the OpenAI Chat Completions API contract, which means that any client designed to work with the OpenAI API can work with the relay by changing only the base URL and the API key. The contract specifies the endpoint path (`/v1/chat/completions`), the request format (a JSON object with `model`, `messages`, and optional parameters), the response format (a JSON object with `choices`, `usage`, and metadata), and the streaming protocol (server-sent events with delta fragments). The relay also implements the `/v1/models` endpoint, which returns the list of available model identifiers, and the `/v1/embeddings` endpoint for text embedding generation.

The request parameters that the relay passes through include the standard OpenAI parameters: `temperature` (controls randomness, with 0 being deterministic and 1 being high-variance), `top_p` (nucleus sampling cutoff), `max_tokens` (maximum generation length), `stream` (whether to stream the response), `tools` and `tool_choice` (for function calling), and `response_format` (for structured outputs). The relay also passes through provider-specific parameters where applicable, though these may not be supported by all upstream models. The following table summarizes the key parameters and their effects.

| Parameter | Type | Default | Effect |
|---|---|---|---|
| `model` | string | required | The model identifier (e.g., `gpt-5.6`, `grok-4.5`, `glm-5.2`, `kimi-k2.6`) |
| `messages` | array | required | The conversation history as a list of role/content objects |
| `temperature` | float | 1.0 | Controls randomness; lower values are more deterministic |
| `top_p` | float | 1.0 | Nucleus sampling cutoff; the model considers tokens with cumulative probability up to `top_p` |
| `max_tokens` | int | model-dependent | Maximum number of tokens to generate in the completion |
| `stream` | bool | false | If true, the response is streamed as server-sent events |
| `tools` | array | null | Tool/function definitions the model may call |
| `tool_choice` | string/object | "auto" | Controls whether and how the model uses tools |
| `response_format` | object | null | Constrains output format (e.g., JSON schema) |
| `stop` | array | null | Sequences that, if generated, stop generation |

For the OpenClaw integration, most of these parameters are managed by the agent loop and the provider connector: the `messages` array is assembled from the session history, the `tools` array is assembled from the session's tool surface, and `stream` is set to true for interactive sessions. The `model` parameter is the one that the user controls most directly, and it is the primary knob that the AIGC Bar integration exposes — switching models is a matter of changing the model identifier in the session configuration, with no other changes required.

## 4.4 Pricing, Token Accounting, and the Cost Model

LLM API pricing is almost universally per-token, with separate rates for input tokens (the prompt) and output tokens (the completion). Some models also charge for "reasoning" or "thinking" tokens — the internal chain-of-thought that reasoning models generate before producing the final answer — at the output rate. The cost of a single request is:

$$\text{Cost} = \frac{N_{\text{prompt}} \cdot P_{\text{in}} + N_{\text{completion}} \cdot P_{\text{out}} + N_{\text{reasoning}} \cdot P_{\text{out}}}{1{,}000{,}000}$$

where $N_{\text{prompt}}$, $N_{\text{completion}}$, and $N_{\text{reasoning}}$ are the token counts and $P_{\text{in}}$ and $P_{\text{out}}$ are the per-million-token prices. The relay's pricing typically tracks the upstream providers' pricing, sometimes with a small markup to cover the relay's operating costs and sometimes with a discount reflecting bulk negotiated rates. The following table shows representative pricing for several models available through the relay (prices are illustrative and subject to change; consult the relay's pricing page for current rates).

| Model | Input ($/M tokens) | Output ($/M tokens) | Context Window | Notes |
|---|---|---|---|---|
| GPT-5.6 (main) | ~5.00 | ~30.00 | 400K | Frontier general-purpose |
| GPT-5.6 (mini) | ~0.40 | ~3.00 | 400K | Cost-optimized frontier |
| Grok 4.5 | ~5.00 | ~25.00 | 256K | Real-time knowledge |
| GLM-5.2 | ~0.90 | ~3.20 | 200K | MoE, bilingual |
| Kimi K2.6 | ~0.95 | ~4.00 | 256K | MoE, long context |
| Claude Sonnet | ~3.00 | ~15.00 | 200K | Nuanced reasoning |
| DeepSeek V3 | ~0.27 | ~1.10 | 128K | Open-source, cost-effective |

The cost differences across models are substantial — a factor of 20 or more between the most and least expensive — and these differences translate directly into the cost of running an OpenClaw session. A session that performs a complex coding task with 50 turns, each involving a 5,000-token context and a 1,000-token completion, would cost roughly $25 on GPT-5.6 (main) but only about $1 on DeepSeek V3. The relay's value is that it makes this cost optimization a configuration choice rather than an integration choice: the same OpenClaw session can be run on either model by changing a single line of configuration, allowing the practitioner to trade off quality and cost per workload.

## 4.5 Reliability, Rate Limits, and the Relay's Operational Role

Beyond pricing and access, the relay provides several operational functions that would otherwise fall to the client. **Rate limiting** is enforced per API key, with limits on both requests per minute and tokens per minute; the relay manages these limits across all upstream providers, so the client sees a single, consistent rate-limit regime rather than a different one per provider. **Failover** is the relay's ability to route a request to a different upstream if the primary upstream is unavailable, which improves availability beyond what any single provider can offer. **Caching** is the relay's ability to return a cached response for an identical request, which reduces both cost and latency for workloads with repetitive request patterns. **Logging and billing** are consolidated, so the client receives a single invoice and a single usage dashboard rather than one per provider.

For the OpenClaw user, these operational functions are largely transparent — they manifest as consistent behavior, fewer rate-limit errors, and a single billing relationship. The one function that the user should be aware of is rate limiting, because it affects how aggressively the agent loop can make requests. OpenClaw's agent loop makes one request per turn, and a session with many rapid turns (such as an autonomous coding task) can approach the rate limit. The relay's rate limits are typically generous enough for interactive use, but for high-throughput batch processing, the user may need to configure concurrency limits in OpenClaw to stay within the relay's limits. We address this in detail in Chapter 7.

---


# 5 Wiring AIGC Bar into OpenClaw: Configuration and Authentication

## 5.1 The Configuration File: Location and Format

OpenClaw reads its configuration from a JSON5 file located, by default, at `~/.openclaw/openclaw.json`. JSON5 is a superset of JSON that allows comments, trailing commas, and unquoted keys, which makes configuration files more readable and maintainable. The configuration file is the single source of truth for the gateway's behavior: it defines the model providers, the authentication profiles, the tool configurations, the agent defaults, and the session settings. Changes to the configuration file are picked up by the gateway on restart (or, for some settings, on reload), which makes iterative configuration straightforward.

The configuration is organized into top-level sections, each governing a different aspect of the gateway's behavior. The `models` section, which is the one we focus on for the AIGC Bar integration, contains two sub-sections: `providers`, which defines the upstream API endpoints and their authentication, and `routes` (or `allowlist`), which specifies which model identifiers are exposed to agent sessions. The following diagram shows the structure of the configuration file and the relationships among its sections.

```mermaid
classDiagram
    class OpenClawConfig {
        +string configPath
        +ModelsSection models
        +ToolsSection tools
        +AgentsSection agents
        +GatewaySection gateway
    }
    class ModelsSection {
        +Map providers
        +List allowlist
        +string defaultModel
    }
    class Provider {
        +string baseUrl
        +string apiKeyEnv
        +List models
        +Map headers
    }
    class AuthProfile {
        +string apiKey
        +string oauthToken
    }
    class ToolsSection {
        +bool codeMode
        +bool web
        +bool media
        +List mcpServers
    }
    class AgentsSection {
        +string defaultModel
        +int maxTurns
        +int contextReserve
    }
    OpenClawConfig *-- ModelsSection
    OpenClawConfig *-- ToolsSection
    OpenClawConfig *-- AgentsSection
    ModelsSection o-- Provider
    Provider ..> AuthProfile : references
```

The `Provider` class in this diagram is the central abstraction for the AIGC Bar integration: it defines a single upstream endpoint (the relay's base URL), the authentication (an API key, referenced by environment variable for security), and the list of model identifiers that the endpoint serves. Multiple providers can coexist in the configuration, allowing the user to mix first-party providers (OpenAI, Anthropic) with the AIGC Bar relay and with other custom endpoints.

## 5.2 Defining the AIGC Bar Custom Provider

The AIGC Bar relay is integrated as a custom provider under the `models.providers` section of the configuration file. The provider definition specifies the base URL, the API key (referenced by environment variable to avoid storing secrets in the config file), and the list of model identifiers that the relay serves. The following JSON5 snippet shows a minimal provider definition:

```json5
// ~/.openclaw/openclaw.json
{
  models: {
    // Custom provider for the AIGC Bar relay
    providers: {
      "aigcbar": {
        // The relay's OpenAI-compatible endpoint
        baseUrl: "https://api.aigc.bar/v1",
        // The API key is read from this environment variable
        apiKeyEnv: "AIGCBAR_API_KEY",
        // The model identifiers this provider serves
        models: [
          "gpt-5.6",
          "gpt-5.6-mini",
          "grok-4.5",
          "glm-5.2",
          "kimi-k2.6",
          "claude-sonnet-4",
          "deepseek-v3",
          "deepseek-r1"
        ]
      }
    },
    // Allowlist the models so agent sessions can select them
    allowlist: [
      "aigcbar/gpt-5.6",
      "aigcbar/gpt-5.6-mini",
      "aigcbar/grok-4.5",
      "aigcbar/glm-5.2",
      "aigcbar/kimi-k2.6",
      "aigcbar/claude-sonnet-4",
      "aigcbar/deepseek-v3",
      "aigcbar/deepseek-r1"
    ],
    // Default model for new sessions
    defaultModel: "aigcbar/gpt-5.6"
  }
}
```

Several aspects of this configuration deserve explanation. First, the provider is given a name (`aigcbar`) that is used as a prefix when referencing its models: the full model route is `aigcbar/gpt-5.6`, not just `gpt-5.6`. This namespacing prevents collisions when multiple providers serve models with the same identifier (for example, both OpenAI and the relay might serve a model called `gpt-5.6`). Second, the `apiKeyEnv` field specifies the name of the environment variable that contains the API key, rather than the key itself; this is a security best practice that keeps secrets out of the configuration file (which may be backed up, version-controlled, or shared). Third, the `models` array lists the model identifiers as the relay knows them, and the `allowlist` array lists the namespaced routes that agent sessions can select; the two arrays correspond element-wise.

## 5.3 Authentication: API Keys and Auth Profiles

The API key is the credential that authenticates the relay to the upstream provider on the client's behalf. For the AIGC Bar relay, the key is obtained from the relay's dashboard after registration at [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F). The key is a long string (typically starting with `sk-`) that should be treated as a secret: it grants the holder the ability to make billable requests against the account, so it should not be shared, committed to version control, or embedded in client-side code.

OpenClaw supports two mechanisms for storing API keys: environment variables (referenced by `apiKeyEnv` in the provider definition) and auth profiles (stored in a separate, access-controlled file). The environment variable approach is simpler and is recommended for most deployments: the key is set in the shell environment before starting the gateway, and the provider definition references it by name. The following shell commands show how to set the key and start the gateway:

```bash
# Set the API key in the environment (add to ~/.bashrc or ~/.zshrc for persistence)
export AIGCBAR_API_KEY="sk-your-aigcbar-key-here"

# Verify the key is set
echo $AIGCBAR_API_KEY

# Start (or restart) the OpenClaw gateway to pick up the new configuration
openclaw gateway restart
```

For multi-user or production deployments, the auth-profile approach is more secure: keys are stored in a separate file (typically `~/.openclaw/auth.json`) with restricted permissions, and the provider definition references the profile by name rather than the environment variable. This allows keys to be rotated without editing the main configuration file, and it allows different agents to use different keys (with different rate limits and billing) through the same provider definition. The following snippet shows the auth-profile variant of the provider definition:

```json5
{
  models: {
    providers: {
      "aigcbar": {
        baseUrl: "https://api.aigc.bar/v1",
        authProfile: "aigcbar-default",  // references an entry in auth.json
        models: [ "gpt-5.6", "grok-4.5", "glm-5.2", "kimi-k2.6" ]
      }
    }
  }
}
```

The corresponding `auth.json` file would contain:

```json5
{
  "aigcbar-default": {
    "apiKey": "sk-your-aigcbar-key-here"
  }
}
```

## 5.4 Verifying the Integration

Once the configuration is in place and the gateway is restarted, the integration can be verified with a few CLI commands. The `openclaw models list` command shows all available model routes, including those provided by the AIGC Bar custom provider. The `openclaw models test` command sends a simple test request to a specified model and prints the response, which verifies end-to-end connectivity. The following transcript shows a typical verification session:

```bash
# List all available models, including the AIGC Bar routes
$ openclaw models list
NAME                       PROVIDER    AUTH
openai/gpt-5.6             openai      ok
openai/gpt-5.6-mini        openai      ok
aigcbar/gpt-5.6            aigcbar     ok
aigcbar/gpt-5.6-mini       aigcbar     ok
aigcbar/grok-4.5           aigcbar     ok
aigcbar/glm-5.2            aigcbar     ok
aigcbar/kimi-k2.6          aigcbar     ok
aigcbar/claude-sonnet-4    aigcbar     ok
aigcbar/deepseek-v3        aigcbar     ok

# Test connectivity to a specific model
$ openclaw models test aigcbar/glm-5.2
Sending test request to aigcbar/glm-5.2...
Response: "Hello! I'm GLM-5.2, ready to help. What would you like to work on?"
Latency: 842ms
Tokens: 12 in / 14 out
Status: OK
```

If the test fails, the error message usually indicates the cause: a 401 error means the API key is invalid or missing; a 404 error means the model identifier is not recognized by the relay; a 429 error means the rate limit has been exceeded; a timeout means the relay or the upstream is unreachable. The following table summarizes the common error codes and their likely causes.

| HTTP Status | Meaning | Likely Cause | Resolution |
|---|---|---|---|
| 401 | Unauthorized | Invalid or missing API key | Check `AIGCBAR_API_KEY` env var or auth profile |
| 403 | Forbidden | Key valid but lacks permission for the model | Check relay dashboard for model access |
| 404 | Not Found | Model identifier not recognized | Verify the model ID in the relay's catalog |
| 429 | Too Many Requests | Rate limit exceeded | Reduce concurrency or upgrade relay tier |
| 500/502/503 | Server Error | Relay or upstream failure | Retry with exponential backoff |
| Timeout | No response | Network issue or upstream overload | Check connectivity; retry |

## 5.5 A Note on First-Party vs. Relay Routing

A common question is whether to route through the relay or through the first-party provider when both are available. The answer depends on the workload and the priorities. For workloads that require the absolute lowest latency or the highest reliability, the first-party provider may be preferable, because it eliminates the relay as a potential point of failure and avoids the small latency overhead of the relay hop. For workloads that prioritize cost, access to many models, or operational simplicity, the relay is preferable, because it consolidates billing, normalizes the API surface, and often offers lower pricing. Many OpenClaw deployments use both: first-party providers for the primary model (where latency and reliability are critical) and the relay for secondary models (where access and cost are the priorities). The configuration supports this naturally, because multiple providers can coexist in the `models.providers` section, and each session can select its model independently.

The following flowchart shows the decision process for routing a session through the relay versus a first-party provider, considering the key factors of cost, latency, model availability, and operational simplicity.

```mermaid
flowchart TD
    START["New agent session"] --> Q1{"Is the model<br/>available first-party?"}
    Q1 -->|"No"| RELAY["Route via AIGC Bar"]
    Q1 -->|"Yes"| Q2{"Is cost the<br/>primary concern?"}
    Q2 -->|"Yes"| RELAY
    Q2 -->|"No"| Q3{"Is sub-100ms<br/>latency critical?"}
    Q3 -->|"Yes"| FIRST["Route via first-party"]
    Q3 -->|"No"| Q4{"Multiple models<br/>needed in session?"}
    Q4 -->|"Yes"| RELAY
    Q4 -->|"No"| FIRST
    RELAY --> SESSION["Session configured with<br/>aigcbar/model-id"]
    FIRST --> SESSION2["Session configured with<br/>openai/model-id"]
    style RELAY fill:#e8f5e9
```

In practice, most OpenClaw deployments that integrate AIGC Bar end up routing the majority of sessions through the relay, because the operational simplicity of a single endpoint and the cost savings across many models outweigh the marginal latency cost. The first-party providers are reserved for the few workloads where the latency or reliability advantage is decisive.

---


# 6 The Agent Loop in Practice: Tool Use, Streaming, and Session Memory

## 6.1 Starting a Session with an AIGC Bar Model

With the provider configured and verified, starting an agent session that uses an AIGC Bar model is a single CLI command. The `openclaw` command (or `openclaw chat` in some versions) starts an interactive session, and the `--model` flag selects the model route. The following command starts a session using GLM-5.2 through the relay:

```bash
$ openclaw --model aigcbar/glm-5.2
[session: default | model: aigcbar/glm-5.2 | context: 200K]

> Read the file src/auth.py and explain how the token validation works.
```

The session header shows the active model route and the context window size, which OpenClaw reads from the provider's model metadata. From this point, the agent loop runs as described in Chapter 3: the user's message is added to the session, the context is assembled, the model is called through the relay, and any tool calls are executed. The user can switch models mid-session with the `/model` command, which is one of the most powerful features of the multi-provider setup:

```
> /model aigcbar/kimi-k2.6
[switched model to aigcbar/kimi-k2.6 | context: 256K]

> Now summarize the entire src/ directory structure and identify the main entry points.
```

This mid-session model switching is the practical embodiment of multi-model orchestration: the practitioner can use a fast, cheap model for routine turns and a powerful, expensive model for the turns that require it, all within a single continuous session. The session history is preserved across the switch, so the new model has full context of the conversation — though it may interpret that context slightly differently than the previous model, which is a factor to be aware of (we discuss this in Chapter 8).

## 6.2 Tool Use: The Mechanics of Function Calling

Tool use is the mechanism that allows the agent to interact with the filesystem, the shell, the network, and external services. When the model decides to call a tool, its response contains a structured tool-call object rather than (or in addition to) plain text. The OpenAI-compatible tool-call format, which the AIGC Bar relay passes through, looks like this in the response:

```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": "I'll read the configuration file first.",
      "tool_calls": [{
        "id": "call_abc123",
        "type": "function",
        "function": {
          "name": "read_file",
          "arguments": "{\"path\": \"src/config.py\"}"
        }
      }]
    }
  }]
}
```

OpenClaw parses this response, executes the `read_file` tool with the specified arguments, and appends the tool's result to the conversation as a `tool` role message. The model then sees the result in its next turn and can proceed accordingly. The tool definitions themselves are passed to the model in the `tools` parameter of the request, as an array of function schemas:

```json
{
  "tools": [{
    "type": "function",
    "function": {
      "name": "read_file",
      "description": "Read the contents of a file at the given path.",
      "parameters": {
        "type": "object",
        "properties": {
          "path": {
            "type": "string",
            "description": "The file path to read."
          }
        },
        "required": ["path"]
      }
    }
  }]
}
```

The quality of tool use depends heavily on the model. Frontier models like the GPT-5.6 series, Claude, and GLM-5.2 have been trained extensively on tool-use data and produce reliable, well-formed tool calls. Smaller or less-aligned models may produce malformed calls (invalid JSON arguments, calls to non-existent tools) more frequently, which requires more robust error handling in the tool executor. The AIGC Bar relay passes tool calls through unchanged, so the tool-use behavior of an OpenClaw session routed through the relay is identical to the behavior when routed through the first-party provider — the relay is transparent to the tool-use mechanism.

## 6.3 Streaming: Server-Sent Events and the User Experience

Streaming is the mechanism that allows the user to see the model's output as it is generated, rather than waiting for the entire response to complete. This is essential for interactive sessions, where the user's perception of responsiveness depends on seeing partial output quickly. The OpenAI-compatible streaming protocol uses server-sent events (SSE): the response is a stream of `data:` lines, each containing a JSON object with a delta (a fragment of the output). The stream terminates with a `data: [DONE]` line.

The AIGC Bar relay supports streaming for all models that support it upstream, and OpenClaw's provider connector handles the SSE parsing and delta concatenation. The following diagram shows the streaming data flow from the upstream model through the relay to the OpenClaw CLI.

```mermaid
sequenceDiagram
    participant M as Upstream Model
    participant R as AIGC Bar Relay
    participant O as OpenClaw Gateway
    participant C as CLI Client

    C->>O: POST /v1/chat/completions (stream=true)
    O->>R: forward request (stream=true)
    R->>M: forward request (stream=true)
    M-->>R: data: {delta: "I'll"}
    R-->>O: data: {delta: "I'll"}
    O-->>C: data: {delta: "I'll"}
    M-->>R: data: {delta: " read"}
    R-->>O: data: {delta: " read"}
    O-->>C: data: {delta: " read"}
    M-->>R: data: {delta: " the file."}
    R-->>O: data: {delta: " the file."}
    O-->>C: data: {delta: " the file."}
    M-->>R: data: [DONE]
    R-->>O: data: [DONE]
    O-->>C: data: [DONE]
```

Streaming has two important properties for the agent loop. First, it allows the user to see the model's reasoning (in models that expose it) and text output in real time, which improves the perceived responsiveness of the session. Second, it allows the tool executor to begin preparing for tool calls before the full response is received — for example, by pre-parsing the tool-call JSON as it streams. OpenClaw uses both of these properties to provide a smooth interactive experience even when individual turns take several seconds.

## 6.4 Session Memory and Compaction in Practice

As a session grows, the conversation history accumulates, and the context window fills. When the assembled context approaches the model's limit, OpenClaw triggers compaction: older turns are summarized into a shorter representation, freeing up context budget for new turns. The compaction threshold is configurable, but the default is typically 80-90% of the model's context window, which leaves enough room for the compaction summary itself and for the current turn.

The compaction process uses the model itself to generate the summary, which means that the quality of compaction depends on the model. A stronger reasoning model produces more accurate and useful summaries, while a weaker model may lose important details. This is one reason why the choice of model matters even for long-running sessions that don't require frontier reasoning: a model that compacts well preserves the session's coherence over many turns, while a model that compacts poorly may cause the session to "forget" important context. The following table shows the compaction behavior for several models, illustrating how the context window size and the compaction quality interact.

| Model | Context Window | Compaction Trigger | Typical Summary Quality | Implication |
|---|---|---|---|---|
| GPT-5.6 | 400K | ~360K tokens | Excellent | Rare compaction; high-fidelity summaries |
| Kimi K2.6 | 256K | ~230K tokens | Very good | Long sessions before compaction |
| GLM-5.2 | 200K | ~180K tokens | Good | Cost-effective for medium sessions |
| Claude Sonnet | 200K | ~180K tokens | Excellent | High-fidelity summaries |
| DeepSeek V3 | 128K | ~115K tokens | Good | Frequent compaction on long sessions |

For sessions that are expected to run very long (hundreds of turns, large file contents, extensive tool outputs), the context window size is a primary model-selection criterion. A session that would require compaction every 20 turns on a 128K-context model might run 60 turns without compaction on a 400K-context model, which preserves verbatim history and can improve performance on tasks that require precise recall. The AIGC Bar integration makes it trivial to switch to a long-context model (such as Kimi K2.6 or the GPT-5.6 series) for such sessions, without changing the session structure or the tool configuration.

## 6.5 The KV Cache and Inference Latency

Behind the streaming and tool-use mechanics, the inference latency that the user experiences is governed by the model's key-value (KV) cache and the prefill-decode decomposition of generation. The KV cache is a data structure that stores the key and value vectors computed during the processing of the prompt, so that they do not need to be recomputed for each generated token. Without the KV cache, generating a 1,000-token completion from a 5,000-token prompt would require processing 5,000 tokens 1,000 times — a total of 5 million token-processing operations. With the KV cache, the prompt is processed once (the prefill phase), and each generated token requires only the processing of that single token against the cached keys and values (the decode phase).

The KV cache size grows linearly with the sequence length and the model's internal dimensions. For a model with $L$ layers, $n_{\mathrm{kv}}$ key-value heads, $d_{h}$ dimensions per head, and a sequence of $n$ tokens, the cache size is:

$$\text{KV cache size} = 2 \cdot L \cdot n_{\mathrm{kv}} \cdot d_{h} \cdot n \cdot \text{bytes per element}$$

The factor of 2 accounts for the separate key and value caches. For a 100-layer model with 8 KV heads (grouped-query attention), 128 dimensions per head, and a 100,000-token sequence, the cache size is approximately $2 \cdot 100 \cdot 8 \cdot 128 \cdot 100{,}000 \cdot 2 = 40.96$ GB (at 16-bit precision), which is a substantial memory footprint and a major constraint on the maximum sequence length that can be served on a given GPU.

The prefill-decode decomposition means that the total latency of a request decomposes into two phases with very different characteristics. The prefill phase processes the entire prompt in parallel (since all tokens are available), and its latency is roughly linear in the prompt length. The decode phase generates tokens one at a time (since each token depends on the previous), and its latency is roughly constant per token. The total latency is:

$$T_{\text{total}} \approx T_{\text{prefill}}(N_{\text{in}}) + N_{\text{out}} \cdot T_{\text{decode}}$$

where $N_{\text{in}}$ is the input length, $N_{\text{out}}$ is the output length, $T_{\text{prefill}}$ is the prefill latency (a function of input length), and $T_{\text{decode}}$ is the per-token decode latency. For the OpenClaw user, this decomposition explains two practical phenomena. First, the time-to-first-token (the latency before the first output appears) is dominated by the prefill phase and thus scales with the prompt length — a session with a long conversation history will have a longer time-to-first-token than a fresh session. Second, the time-to-completion (the total latency) is dominated by the decode phase for long outputs, and thus scales with the output length — generating a 2,000-token response takes roughly twice as long as generating a 1,000-token response, regardless of the prompt length. Streaming mitigates the perceived latency of the decode phase (the user sees output immediately), but it does not reduce the actual latency.

## 6.6 Reasoning Models and the Thinking Phase

A recent development in the LLM landscape is the reasoning model: a model that generates an internal chain-of-thought before producing its final answer. The GPT-5.6 series, Grok 4.5, DeepSeek R1, and Kimi K2.6 all offer reasoning variants (sometimes called "thinking" or "extended thinking" modes) that produce a separate reasoning trace, which is then used to condition the final response. The reasoning trace is not shown to the user by default (it is an internal computation), but it is billed as output tokens, which affects the cost.

The reasoning phase has implications for the agent loop that the practitioner should understand. First, reasoning models have a longer time-to-first-token for the final answer, because the reasoning trace is generated first; this can be mitigated by streaming the reasoning trace to the user (which OpenClaw supports), providing feedback that the model is "thinking." Second, reasoning models produce higher-quality tool-call decisions on complex tasks, because the reasoning trace allows the model to plan its actions before committing to them. Third, reasoning models consume more output tokens (the reasoning trace plus the final answer), which increases the cost per turn. The following table compares the reasoning and non-reasoning variants of several models.

| Model | Variant | Reasoning Tokens | Typical Latency | Best For |
|---|---|---|---|---|
| GPT-5.6 | main (thinking) | yes (billed) | higher | Complex planning, hard reasoning |
| GPT-5.6 | mini (non-thinking) | no | lower | Routine tasks, high throughput |
| Grok 4.5 | thinking | yes (billed) | higher | Complex reasoning with real-time data |
| Grok 4.5 | fast | no | lower | Quick responses, conversational |
| DeepSeek R1 | reasoning | yes (billed) | higher | Cost-effective hard reasoning |
| DeepSeek V3 | standard | no | lower | Cost-effective routine tasks |

The AIGC Bar relay exposes both variants where available, and the OpenClaw user can switch between them mid-session with the `/model` command. A productive pattern is to use a non-reasoning variant for routine turns (file reads, simple lookups, formatting) and switch to a reasoning variant for complex turns (debugging, architecture decisions, multi-step planning). This pattern, which we elaborate in Chapter 7, is one of the most effective ways to balance quality and cost in an OpenClaw deployment.

---


# 7 Multi-Model Orchestration: Routing, Fallbacks, and Cost Control

## 7.1 The Case for Multi-Model Routing

The default OpenClaw configuration uses a single model for all sessions and all turns, which is the simplest setup but rarely the optimal one. Different models have different strengths — the GPT-5.6 series excels at complex reasoning, GLM-5.2 at bilingual tasks, Kimi K2.6 at long-context analysis, DeepSeek V3 at cost-effective routine work — and a workload that spans multiple task types is best served by routing each turn to the model that best fits its characteristics. Multi-model routing is the practice of selecting the model for each turn (or each session) based on the task's characteristics, with the goal of optimizing quality, cost, or latency — or some combination of the three.

The AIGC Bar integration makes multi-model routing practical because it eliminates the integration overhead that would otherwise make it prohibitive. Without a relay, routing different turns to different models requires maintaining separate API clients for each provider, each with its own authentication, its own request format, and its own error handling. With the relay, all models are accessible through a single client (the OpenClaw provider connector) with a uniform interface, and routing becomes a matter of selecting the model identifier for each request. The following diagram shows the multi-model routing architecture.

```mermaid
flowchart TD
    subgraph Session["Agent Session"]
        TURN["Turn N"] --> ROUTER{"Model Router"}
        ROUTER -->|"simple lookup"| M1["aigcbar/glm-5.2<br/>cheap, fast"]
        ROUTER -->|"complex reasoning"| M2["aigcbar/gpt-5.6<br/>powerful, expensive"]
        ROUTER -->|"long context"| M3["aigcbar/kimi-k2.6<br/>256K context"]
        ROUTER -->|"code generation"| M4["aigcbar/claude-sonnet-4<br/>strong coding"]
        ROUTER -->|"current events"| M5["aigcbar/grok-4.5<br/>real-time data"]
    end
    M1 --> RELAY["AIGC Bar Relay"]
    M2 --> RELAY
    M3 --> RELAY
    M4 --> RELAY
    M5 --> RELAY
    RELAY --> UP["Upstream Providers"]
    style ROUTER fill:#fff3e0
    style RELAY fill:#e8f5e9
```

The model router in this diagram can be implemented at several levels of sophistication. The simplest is manual routing: the user explicitly switches models with the `/model` command when they know the upcoming turn requires a different model's strengths. This is effective for interactive sessions where the user has domain knowledge of the task. The next level is rule-based routing: the session is configured with rules that select the model based on the turn's characteristics (for example, "use GLM-5.2 for turns under 2,000 tokens, use Kimi K2.6 for turns that reference files over 50,000 tokens"). This is effective for semi-automated workflows. The most sophisticated level is learned routing: a lightweight classifier (often a small, fast model) is trained to predict the best model for each turn based on historical performance data. This is effective for high-volume production deployments where the routing decisions are too frequent for manual or rule-based approaches.

## 7.2 Fallback Chains and Resilience

Beyond routing for optimization, multi-model configuration provides resilience: if one model or provider is unavailable, the session can fall back to another. This is particularly valuable for long-running autonomous sessions, where a single provider outage should not cause the entire session to fail. OpenClaw supports fallback chains through the provider configuration: a model route can specify a list of fallback models that are tried in order if the primary model fails.

The fallback mechanism works as follows. When a request to the primary model fails with a transient error (a 429 rate limit, a 500 server error, or a timeout), OpenClaw retries the request with the first fallback model. If the fallback also fails, the second fallback is tried, and so on. If all fallbacks fail, the turn fails and the user is notified. The fallback models should be chosen to be functionally similar to the primary (so that the session's behavior is consistent) but served by different upstream providers (so that a provider outage does not affect all fallbacks). The following configuration snippet shows a fallback chain that uses the GPT-5.6 series as the primary, with Claude Sonnet and GLM-5.2 as fallbacks:

```json5
{
  models: {
    routes: {
      "primary-with-fallbacks": {
        primary: "aigcbar/gpt-5.6",
        fallbacks: [
          "aigcbar/claude-sonnet-4",
          "aigcbar/glm-5.2"
        ],
        retryPolicy: {
          maxRetries: 2,
          backoff: "exponential",
          initialDelayMs: 500
        }
      }
    },
    defaultModel: "primary-with-fallbacks"
  }
}
```

The retry policy specifies how many times to retry each model before moving to the fallback, and the backoff strategy (exponential is recommended) prevents the retries from overwhelming the failing provider. The following state diagram shows the fallback decision process.

```mermaid
stateDiagram-v2
    [*] --> Primary: send request
    Primary --> Success: 200 OK
    Primary --> Retry: 429/500/timeout
    Retry --> Primary: backoff elapsed
    Retry --> Fallback1: maxRetries exceeded
    Fallback1 --> Success: 200 OK
    Fallback1 --> Fallback2: 429/500/timeout
    Fallback2 --> Success: 200 OK
    Fallback2 --> Failed: all fallbacks exhausted
    Success --> [*]
    Failed --> [*]
```

The fallback chain provides a level of resilience that is difficult to achieve with first-party providers alone, because it spans multiple upstream providers through the relay. A session configured with a fallback chain can survive an outage of any single upstream provider, which is a meaningful reliability improvement for production deployments.

## 7.3 Cost Control: Budgets, Quotas, and Model Selection

Cost is a primary concern for any non-trivial OpenClaw deployment, because agent sessions can consume large numbers of tokens — a complex coding task might involve 50 turns, each with a 5,000-token context and a 1,000-token completion, for a total of 300,000 tokens. At the GPT-5.6 (main) pricing of $5/M input and $30/M output, such a session would cost roughly $25; at the DeepSeek V3 pricing of $0.27/M input and $1.10/M output, it would cost roughly $1. The 25x cost difference makes model selection a powerful cost-control lever, and the AIGC Bar integration makes it trivial to apply.

The most effective cost-control strategy is to match the model to the turn's requirements. Not every turn in an agent session requires frontier reasoning: routine file reads, simple lookups, and formatting tasks can be handled by cheaper models without quality loss, while complex reasoning, planning, and code generation require the more expensive models. A practical heuristic is the "80/20" rule: 80% of turns can be handled by a cost-effective model (such as GLM-5.2 or DeepSeek V3), and 20% require a frontier model (such as GPT-5.6 or Claude). This heuristic, applied through manual or rule-based routing, can reduce the total session cost by 5-10x compared to using a frontier model for every turn, with minimal quality impact.

The following table shows a representative cost comparison for a 50-turn coding session under different routing strategies, assuming an average of 5,000 input tokens and 1,000 output tokens per turn.

| Routing Strategy | Models Used | Cost per Session | Quality | Best For |
|---|---|---|---|---|
| All frontier | GPT-5.6 for all turns | ~$25 | Highest | Mission-critical tasks |
| All cost-effective | DeepSeek V3 for all turns | ~$1 | Good | High-volume, cost-sensitive |
| 80/20 hybrid | GLM-5.2 (80%) + GPT-5.6 (20%) | ~$4 | High | Balanced production |
| Reasoning-aware | DeepSeek V3 (routine) + R1 (hard) | ~$2 | High | Reasoning-heavy tasks |
| Long-context aware | GLM-5.2 (short) + Kimi K2.6 (long) | ~$3 | High | Variable-length sessions |

Beyond model selection, OpenClaw supports per-session and per-account budgets that cap the total token spend. When a budget is exceeded, the session is either switched to a cheaper model or terminated, depending on the configuration. This prevents runaway costs from bugs (such as an agent loop that doesn't terminate) or from unexpectedly large workloads. The budget mechanism is particularly valuable for autonomous sessions that run without human supervision, where a bug could otherwise consume significant budget before being noticed.

## 7.4 Concurrency and Throughput for Batch Workloads

While interactive OpenClaw sessions are inherently serial (one turn at a time, waiting for the user between turns), batch workloads — such as processing a large collection of files, running an evaluation suite, or generating documentation for a codebase — can benefit from concurrency. Running multiple agent sessions in parallel, each handling a portion of the workload, can reduce the total wall-clock time dramatically, but it requires careful management of the relay's rate limits and the gateway's resource usage.

OpenClaw supports concurrent sessions through its CLI: multiple `openclaw` invocations can run in parallel, each with its own session, and the gateway multiplexes their requests to the configured providers. The concurrency limit is determined by the relay's rate limit (typically expressed as requests per minute and tokens per minute) and by the gateway's capacity (CPU, memory, and file descriptor limits). The following shell snippet shows a simple parallel batch processor that runs 10 concurrent sessions, each processing a portion of a file list:

```bash
# Split a list of files into 10 chunks and process each chunk in a separate session
split -n l/10 file_list.txt chunk_

# Run 10 concurrent OpenClaw sessions, each processing one chunk
for chunk in chunk_*; do
  openclaw --model aigcbar/glm-5.2 \
    --session "batch-$chunk" \
    --prompt-file process_files.txt \
    --input-file "$chunk" \
    --output "results-$chunk.jsonl" &
done

# Wait for all sessions to complete
wait
echo "All batch sessions complete."
```

The optimal concurrency depends on the relay's rate limits and the average request size. A practical starting point is to set concurrency to the rate limit (in requests per minute) divided by the average request duration (in minutes), then tune upward until rate-limit errors begin to appear, then back off by 20%. This empirical tuning is more reliable than theoretical calculation, because the actual rate limits and latencies vary by model, time of day, and relay load. The following table summarizes the concurrency considerations for different workload types.

| Workload Type | Typical Concurrency | Rate Limit Consideration | Recommended Model |
|---|---|---|---|
| Interactive session | 1 (serial) | n/a | Frontier (GPT-5.6, Claude) |
| Small batch (10-50 tasks) | 5-10 | Monitor 429 errors | Mixed (cost-effective + frontier) |
| Large batch (1000+ tasks) | 20-50 | Use batch API if available | Cost-effective (GLM-5.2, DeepSeek) |
| Long-running autonomous | 1-3 | Long sessions, high total tokens | Long-context (Kimi K2.6) |

## 7.5 Observability: Logging, Metrics, and Cost Tracking

Operating a multi-model OpenClaw deployment requires visibility into the system's behavior: which models are being used, how much they cost, what the latency and error rates are, and where the bottlenecks lie. OpenClaw provides several observability mechanisms, and the AIGC Bar relay's consolidated billing and logging complement these with a cross-model view.

At the session level, OpenClaw logs each turn's model, token counts, latency, and tool calls, which can be reviewed with the `openclaw session inspect` command. At the gateway level, OpenClaw exposes metrics (typically through a Prometheus-compatible endpoint) that aggregate across sessions: total requests, total tokens, error rates, latency distributions, and per-model breakdowns. At the relay level, the AIGC Bar dashboard shows the consolidated usage across all models, with breakdowns by model, by time period, and by API key. The following table summarizes the key metrics that the practitioner should monitor.

| Metric | Source | What It Reveals | Action Threshold |
|---|---|---|---|
| Total token spend | Relay dashboard | Cost trajectory | Alert if exceeding budget by 10% |
| Per-model token distribution | Relay dashboard | Routing effectiveness | Investigate if one model dominates unexpectedly |
| Request latency (p50, p95) | Gateway metrics | User experience | Investigate if p95 > 5s for interactive |
| Error rate | Gateway metrics | Reliability | Investigate if > 1% |
| Rate-limit hits (429) | Gateway metrics | Concurrency tuning | Reduce concurrency if frequent |
| Tool-call success rate | Session logs | Tool reliability | Investigate if < 95% |
| Compaction frequency | Session logs | Context window sizing | Consider longer-context model if frequent |

Monitoring these metrics transforms OpenClaw operations from a black box into a measurable, optimizable system. The unified view that the relay provides is particularly valuable here, because it allows direct comparison of models on identical workloads — a comparison that is difficult or impossible when each model's metrics live in a separate provider dashboard.

## 7.6 Security Considerations: Keys, Secrets, and Data Handling

Integrating a relay into an OpenClaw deployment introduces security considerations that the practitioner should address proactively. The first is API key management: the AIGC Bar API key is a credential that grants billable access to the account, and it should be protected accordingly. Best practices include storing the key in an environment variable or an access-controlled auth profile (never in the configuration file or in version control), rotating the key periodically, and using separate keys for different environments (development, staging, production) to limit the blast radius of a compromise.

The second consideration is data handling: when an agent session routes through the relay, the session's conversation history (including any file contents, tool outputs, and user messages) is transmitted to the relay and then to the upstream provider. For workloads that involve sensitive data — proprietary code, personal information, confidential documents — the practitioner should understand the relay's data retention policy and the upstream providers' data usage policies. Most providers offer a "zero data retention" or "enterprise" tier that does not use request data for training, and the relay should be configured to route sensitive workloads through these tiers. The following table summarizes the security considerations and their mitigations.

| Consideration | Risk | Mitigation |
|---|---|---|
| API key exposure | Unauthorized billable access | Use env vars or auth profiles; rotate regularly |
| Data in transit | Interception of conversation data | Use HTTPS (relay enforces this); verify TLS |
| Data at rest (relay) | Relay retains conversation logs | Review relay's retention policy; use zero-retention tier |
| Data at rest (provider) | Provider uses data for training | Use enterprise/zero-retention tiers for sensitive data |
| Upstream availability | Provider outage disrupts sessions | Configure fallback chains (Section 7.2) |
| Cost overrun | Bug or workload spike causes unexpected spend | Set per-session and per-account budgets |

Addressing these considerations is not optional for production deployments: a single compromised API key or a single data leak can have significant financial and reputational consequences. The AIGC Bar relay's consolidated key management and the OpenClaw configuration's support for environment-variable-based key storage provide the tools needed to implement these mitigations, but the practitioner is responsible for applying them.

---


# 8 Evaluation, Reliability, and the Road Ahead

## 8.1 The Benchmark Landscape

Evaluating LLMs is a notoriously difficult problem, because the capabilities that matter — reasoning, instruction following, coding, tool use — are hard to capture in a single metric. The community has converged on a set of benchmarks that each measure a different facet of model capability, and the AIGC Bar relay's catalog spans models that excel on different benchmarks. Understanding this landscape is essential for the OpenClaw practitioner, because model selection should be driven by the benchmarks that are most relevant to the target workload.

The most widely cited benchmarks include MMLU (Massive Multitask Language Understanding), which tests broad knowledge across 57 subjects; GPQA (Graduate-Level Google-Proof Q&A), which tests reasoning at the PhD level; HumanEval and MBPP, which test code generation; SWE-bench, which tests the ability to resolve real-world GitHub issues; and the LMSYS Chatbot Arena, which measures human preference through blind pairwise comparisons. The following table summarizes the major benchmarks and their characteristics.

| Benchmark | What It Measures | Format | Relevance to OpenClaw |
|---|---|---|---|
| MMLU | Broad knowledge | Multiple choice | General assistant capability |
| GPQA | Graduate-level reasoning | Multiple choice | Complex reasoning tasks |
| HumanEval | Code generation | Function completion | Coding agent tasks |
| SWE-bench | Real-world issue resolution | Repository + issue | Autonomous coding agents |
| Chatbot Arena | Human preference | Blind pairwise | Overall user satisfaction |
| BrowseComp | Web browsing capability | Information seeking | Research and lookup tasks |
| Humanity's Last Exam | Expert-level reasoning | Open-ended | Frontier reasoning capability |

SWE-bench (Jimenez et al., 2024) deserves particular attention because it is the most direct measure of the agentic coding capability that OpenClaw is designed to support. The benchmark consists of real GitHub issues from popular Python repositories, where the agent is given the repository state and the issue description and must produce a patch that resolves the issue. The "Verified" subset, which consists of 500 human-validated instances, is the most reliable version and is the one most commonly cited. Performance on SWE-bench correlates strongly with the kind of multi-step, tool-using reasoning that OpenClaw sessions require, which makes it a particularly relevant benchmark for model selection in coding-agent deployments.

## 8.2 Model Selection: A Decision Framework

Given the diversity of models in the AIGC Bar catalog and the diversity of workloads that OpenClaw can be applied to, model selection is a multi-dimensional optimization problem. The practitioner must balance quality (does the model produce correct, useful outputs?), cost (how much does it cost per token, and how many tokens does the workload consume?), latency (how long does each turn take?), and context window (is the window large enough for the workload's conversation history?). The following decision framework, expressed as a flowchart, guides the selection process.

```mermaid
flowchart TD
    START["New workload"] --> Q1{"Coding task?"}
    Q1 -->|"Yes"| Q2{"Complex / multi-file?"}
    Q2 -->|"Yes"| CODE1["GPT-5.6 or Claude Sonnet<br/>(strong coding + reasoning)"]
    Q2 -->|"No"| CODE2["GLM-5.2 or DeepSeek V3<br/>(cost-effective coding)"]
    Q1 -->|"No"| Q3{"Long context needed<br/>(>100K tokens)?"}
    Q3 -->|"Yes"| LONG["Kimi K2.6 (256K)<br/>or GPT-5.6 (400K)"]
    Q3 -->|"No"| Q4{"Bilingual EN-ZH?"}
    Q4 -->|"Yes"| BILING["GLM-5.2<br/>(bilingual optimized)"]
    Q4 -->|"No"| Q5{"Current events<br/>/ real-time data?"}
    Q5 -->|"Yes"| REAL["Grok 4.5<br/>(real-time knowledge)"]
    Q5 -->|"No"| Q6{"Cost-sensitive<br/>high volume?"}
    Q6 -->|"Yes"| CHEAP["DeepSeek V3<br/>(lowest cost)"]
    Q6 -->|"No"| GENERAL["GPT-5.6 or Claude<br/>(frontier general-purpose)"]
    style CODE1 fill:#e8f5e9
    style LONG fill:#e8f5e9
    style GENERAL fill:#e8f5e9
```

This framework is a starting point, not a prescription: the practitioner should validate the selected model on a representative sample of the workload before committing to it, and should be prepared to switch models as the workload evolves or as new models become available in the relay's catalog. The AIGC Bar integration makes this validation and switching nearly frictionless, which is its primary practical value.

## 8.3 Building an Empirical Evaluation Pipeline

The benchmarks and decision frameworks discussed above provide a useful starting point, but they are no substitute for empirical evaluation on the specific workload that an OpenClaw deployment will face. A robust evaluation pipeline has several components that the practitioner should invest in early, because the cost of building it is amortized across every model selection decision that follows. The first component is a representative evaluation set: a collection of inputs (prompts, conversations, file contents) that reflects the distribution of inputs the deployment will encounter in production, along with reference outputs or quality judgments for each. The evaluation set should be large enough to detect meaningful differences between models (typically hundreds to thousands of examples) and should be stratified to cover the important subpopulations of the workload.

The second component is a quality metric: a quantitative measure of output quality that can be computed automatically and that correlates with human judgment. For some tasks (classification, extraction, structured generation), exact-match or F1 metrics are appropriate; for open-ended generation, LLM-as-a-judge metrics (using a strong model to rate the outputs of candidate models) have become the de facto standard, despite their known biases. The third component is a comparison protocol that controls for randomness and statistical significance: because LLM outputs are stochastic at non-zero temperature, comparisons must be repeated across many inputs and analyzed with appropriate statistical tests. The fourth component is a cost and latency tracking layer that records, for each evaluation run, the token consumption, dollar cost, and latency of each model.

The AIGC Bar integration provides unique value for the evaluation pipeline because all models are accessed through the same endpoint with the same billing and observability infrastructure. This allows the evaluation pipeline to collect comparable metrics across models without the per-provider integration overhead that would otherwise dominate the effort. The following state diagram illustrates the lifecycle of an empirical evaluation pipeline, from initial model selection through production deployment and ongoing monitoring.

```mermaid
stateDiagram-v2
    [*] --> CandidateSelection
    CandidateSelection --> EvalSetPrep: assemble representative inputs
    EvalSetPrep --> OfflineEval: run all candidates via AIGC Bar
    OfflineEval --> StatisticalAnalysis: compute metrics + CIs
    StatisticalAnalysis --> CostLatencyJoin: merge with cost/latency data
    CostLatencyJoin --> DecisionGate: quality vs cost tradeoff
    DecisionGate --> CanaryDeploy: candidate wins
    DecisionGate --> CandidateSelection: no clear winner
    CanaryDeploy --> OnlineEval: route 5% of OpenClaw sessions
    OnlineEval --> ProductionDeploy: metrics hold
    OnlineEval --> Rollback: metrics degrade
    ProductionDeploy --> ContinuousMonitor: 100% of sessions
    ContinuousMonitor --> CandidateSelection: new model in catalog
    Rollback --> CandidateSelection
    ProductionDeploy --> [*]: stable
```

This pipeline is not a one-time exercise; it is a continuous process that should be re-run whenever a new model is added to the relay's catalog, whenever the workload distribution shifts, or whenever the cost or latency requirements change. The discipline of continuous evaluation is what separates mature OpenClaw deployments from fragile ones, and the AIGC Bar integration is the infrastructure that makes it practical.

## 8.4 Common Pitfalls and How to Avoid Them

Integrating a relay into an OpenClaw deployment is straightforward in principle, but several common pitfalls can degrade the experience or introduce subtle bugs. The first pitfall is **model identifier mismatch**: the relay's model identifiers must exactly match those in the `models` array of the provider configuration, and a typo or a version mismatch (for example, `gpt-5.6` vs. `gpt-5.6-main`) will cause requests to fail with a 404 error. The mitigation is to verify the identifiers with the `openclaw models list` command after configuration and to use the relay's `/v1/models` endpoint to confirm the available identifiers.

The second pitfall is **context window overflow**: a session that works fine on a 400K-context model may fail when switched to a 128K-context model, because the conversation history exceeds the smaller window. The mitigation is to be aware of each model's context window (the `openclaw models list` command shows it) and to trigger compaction manually (with the `/compact` command) before switching to a smaller-context model if the session history is long.

The third pitfall is **tool-call format incompatibility**: while the OpenAI-compatible tool-call format is widely supported, some models may produce slightly different tool-call structures (for example, different JSON argument formats or different tool-call ID conventions). The mitigation is to test tool use with each model before relying on it in production, and to configure the tool executor to be lenient in parsing tool-call arguments.

The fourth pitfall is **cost surprises from reasoning models**: reasoning models generate internal chain-of-thought tokens that are billed as output tokens, which can significantly increase the cost per turn. The mitigation is to be aware of which models are reasoning models (the relay's catalog usually indicates this) and to monitor the token usage closely when first using a reasoning model.

The fifth pitfall is **rate-limit exhaustion in batch workloads**: running many concurrent sessions can exceed the relay's rate limits, causing 429 errors that cascade into failures. The mitigation is to tune the concurrency empirically (as described in Section 7.4) and to configure retry-with-backoff in the provider definition.

The following table summarizes these pitfalls and their mitigations.

| Pitfall | Symptom | Mitigation |
|---|---|---|
| Model identifier mismatch | 404 errors on requests | Verify identifiers with `models list` |
| Context window overflow | Truncated context or errors on model switch | Check context window; compact before switching |
| Tool-call format incompatibility | Malformed tool calls or parse errors | Test tool use per model; lenient parsing |
| Cost surprises from reasoning | Higher-than-expected token bills | Identify reasoning models; monitor usage |
| Rate-limit exhaustion in batch | 429 errors in concurrent sessions | Tune concurrency; configure retry/backoff |

## 8.5 The Road Ahead: Emerging Trends and Open Problems

The LLM landscape is evolving rapidly, and several emerging trends will shape the future of platforms like OpenClaw and relays like AIGC Bar. The first trend is the convergence of reasoning and acting: models are increasingly being trained to interleave reasoning traces and tool actions natively (rather than through prompting), which blurs the line between the ReAct loop and the model's internal computation. This trend will likely make agent loops faster and more reliable, but it will also make the choice of model more consequential, as the quality of the native reasoning-acting integration will vary across models.

The second trend is the growth of context windows: the 2M-token context windows that are now appearing in frontier models will eventually make session compaction largely unnecessary for most workloads, but they will also make the cost of long sessions more salient (since a 2M-token context at $5/M input costs $10 per turn just for the prompt). The relay's role in providing cost-effective access to long-context models will become more important as these windows grow.

The third trend is the maturation of the Model Context Protocol and similar standards: as more tools and services expose MCP interfaces, the OpenClaw tool surface will expand dramatically, and the agent loop will be able to orchestrate increasingly complex workflows. The relay's role here is to provide access to the models that are best at tool use, which will become a more important model-selection criterion.

The fourth trend is the increasing importance of evaluation: as the number of models grows, the cost of making the wrong model-selection decision grows with it, and the discipline of empirical evaluation will become a core competency of any serious OpenClaw deployment. The relay's role in providing comparable access to many models is what makes this evaluation practical.

For practitioners, the practical implication of these trends is that OpenClaw deployments require ongoing attention to evaluation, monitoring, and refinement. A model that performs well today may be superseded by a better or cheaper model tomorrow; a tool configuration that works well for one model may need adjustment for another; and the failure modes of any given model must be understood and accounted for in the session's error handling. The unified relay platform is the natural substrate for this ongoing optimization, because it reduces the cost of experimentation and the friction of switching. Developers who build on a relay like AIGC Bar are positioned to adopt new models as they appear, to compare them rigorously against incumbents, and to route traffic to the best option at any given time — which is, in the final analysis, the core operational discipline of production agent engineering.

## 8.6 Conclusion

This article has provided a theoretically grounded, end-to-end treatment of integrating the AIGC Bar relay into an OpenClaw deployment. We began from the mathematical foundations of autoregressive language modeling and the Transformer architecture, proceeded through the OpenClaw agent loop and the OpenAI-compatible API contract, and arrived at concrete configuration files, command-line invocations, and operational patterns for multi-model orchestration. The central insight is that the relay's value is not merely cost savings or access simplification, but the enablement of a fundamentally different operational model: one in which the practitioner can match the model to the task at the granularity of individual turns, can fall back across providers for resilience, and can continuously evaluate and refine the model selection as the landscape evolves.

The configuration patterns we have presented — the custom provider definition, the auth profile, the fallback chain, the multi-model routing rules, the budget and concurrency controls — are the building blocks of this operational model. Each of them is grounded in the theoretical foundations we developed in the early chapters: the scaling laws explain why different models have different quality-cost tradeoffs; the attention mechanism and KV cache explain why context windows and latency behave as they do; the ReAct loop and tool-use mechanics explain why the agent loop is structured as it is; and the alignment layer explains why different models exhibit different behavioral profiles. The practitioner who understands these foundations is equipped not merely to configure OpenClaw with AIGC Bar, but to reason about the configuration, to diagnose problems, and to adapt the deployment as the underlying technologies continue to evolve.

The AIGC Bar relay, accessible at [AIGC Bar](https://api.aigc.bar/sign-up?aff=UP4F), provides the unified endpoint that makes all of this practical. By exposing dozens of frontier models — including the GPT-5.6 series, Grok 4.5, GLM-5.2, Kimi K2.6, Claude, Gemini, and DeepSeek — through a single OpenAI-compatible API, it transforms the multi-model OpenClaw deployment from an integration challenge into a configuration exercise. The result is a platform that is simultaneously more capable (access to the best model for each task), more economical (cost optimization through model matching), and more resilient (fallback across providers) than any single-model deployment can be. For the developer, the researcher, or the technical decision-maker who wants to harness the full power of the contemporary LLM ecosystem without being locked into a single provider, this combination of OpenClaw and AIGC Bar represents the state of the art.

---

## References

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). **Attention Is All You Need.** *Advances in Neural Information Processing Systems 30 (NeurIPS 2017).* arXiv:1706.03762. https://arxiv.org/abs/1706.03762 — The foundational paper introducing the Transformer architecture, on which every model in the AIGC Bar catalog is built.

2. Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., & Amodei, D. (2020). **Scaling Laws for Neural Language Models.** arXiv:2001.08361. https://arxiv.org/abs/2001.08361 — The paper establishing the power-law scaling relationships that drive model-size decisions.

3. Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., Casas, D. d. L., Hendricks, L. A., Welbl, J., Clark, A., et al. (2022). **Training Compute-Optimal Large Language Models.** *NeurIPS 2022.* arXiv:2203.15556. https://arxiv.org/abs/2203.15556 — The "Chinchilla" paper revising the Kaplan scaling laws and establishing the compute-optimal token-to-parameter ratio.

4. Wei, J., Wang, X., Schuurmans, D., Bosma, M., Chi, E., Le, Q., & Zhou, D. (2022). **Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.** *NeurIPS 2022.* arXiv:2201.11903. https://arxiv.org/abs/2201.11903 — The paper showing that eliciting step-by-step reasoning improves performance on arithmetic, commonsense, and symbolic tasks.

5. Wei, J., Tay, Y., Bommasani, R., Raffel, C., Zoph, B., Borgeaud, S., Yogatama, D., Bosma, M., Zhou, D., Metzler, D., et al. (2022). **Emergent Abilities of Large Language Models.** *TMLR 2022.* arXiv:2206.07682. https://arxiv.org/abs/2206.07682 — The paper documenting capabilities that arise from scale rather than from architectural innovation.

6. Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., et al. (2022). **Training language models to follow instructions with human feedback.** *NeurIPS 2022.* arXiv:2203.02155. https://arxiv.org/abs/2203.02155 — The InstructGPT paper introducing the RLHF alignment pipeline used in modern frontier models.

7. Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). **ReAct: Synergizing Reasoning and Acting in Language Models.** *ICLR 2023.* arXiv:2210.03629. https://arxiv.org/abs/2210.03629 — The paper introducing the reasoning-then-acting loop that the OpenClaw agent loop implements.

8. Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Zettlemoyer, L., Cancedda, N., & Scialom, T. (2023). **Toolformer: Language Models Can Teach Themselves to Use Tools.** *NeurIPS 2023.* arXiv:2302.04761. https://arxiv.org/abs/2302.04761 — The paper demonstrating that models can be fine-tuned to call tools autonomously.

9. Yao, S., Yu, D., Zhao, J., Shafran, I., Griffiths, T. L., Cao, Y., & Narasimhan, K. (2023). **Tree of Thoughts: Deliberate Problem Solving with Large Language Models.** *NeurIPS 2023.* arXiv:2305.10601. https://arxiv.org/abs/2305.10601 — The paper generalizing chain-of-thought into a branching search procedure.

10. Shinn, N., Cassano, F., Berman, E., Gopinath, A., Narasimhan, K., & Yao, S. (2023). **Reflexion: Language Agents with Verbal Reinforcement Learning.** *NeurIPS 2023.* arXiv:2303.11366. https://arxiv.org/abs/2303.11366 — The paper introducing verbal reinforcement learning through self-reflection memory.

11. Rafailov, R., Sharma, A., Mitchell, E., Manning, C. D., Ermon, S., & Finn, C. (2023). **Direct Preference Optimization: Your Language Model is Secretly a Reward Model.** *NeurIPS 2023.* arXiv:2305.18290. https://arxiv.org/abs/2305.18290 — The DPO paper simplifying RLHF into a supervised learning objective.

12. Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. (2024). **SWE-bench: Can Language Models Resolve Real-world Github Issues?** *ICLR 2024.* arXiv:2310.06770. https://arxiv.org/abs/2310.06770 — The benchmark for evaluating coding agents on real-world software issues.

13. Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). **RoFormer: Enhanced Transformer with Rotary Position Embedding.** arXiv:2104.09864. https://arxiv.org/abs/2104.09864 — The paper introducing rotary position embeddings (RoPE), the dominant positional encoding in modern LLMs.

14. Fedus, W., Zoph, B., & Shazeer, N. (2022). **Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.** *Journal of Machine Learning Research 23(120).* arXiv:2101.03961. https://arxiv.org/abs/2101.03961 — The foundational paper on Mixture-of-Experts routing used in modern sparse models.

15. Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). **Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.** *ICLR 2017.* arXiv:1701.06538. https://arxiv.org/abs/1701.06538 — The paper introducing the sparsely-gated MoE layer that underlies modern MoE architectures.

16. Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.** arXiv:2305.13245. https://arxiv.org/abs/2305.13245 — The paper introducing grouped-query attention, now standard in frontier models for KV cache efficiency.

17. Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E., et al. (2023). **Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.** *NeurIPS 2023 Datasets and Benchmarks.* arXiv:2306.05685. https://arxiv.org/abs/2306.05685 — The paper introducing the LMSYS Chatbot Arena methodology for human-preference evaluation.

18. OpenClaw Documentation. **Gateway Architecture, Agent Loop, Model Providers, Configuration, Authentication, Session Management, MCP.** https://docs.openclaw.ai/ — The official OpenClaw documentation, referenced for the architectural descriptions and configuration patterns in Chapters 3, 5, and 6.

19. AIGC Bar. **Unified LLM API Relay Station.** https://api.aigc.bar/ — The AIGC Bar relay platform, referenced for the model catalog, pricing, and API contract described in Chapter 4.
