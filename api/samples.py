"""Curated sample study packs for instant onboarding and realistic teach-back demos."""

SAMPLE_PACKS = [
    {
        "id": "raft-consensus",
        "title": "Raft Distributed Consensus",
        "subtitle": "Leader election, majority quorums, and why split-brain stays impossible",
        "estimated_minutes": 4,
        "starter_attempt": (
            "Okay, so in Raft, nodes elect a single leader using randomized election timers so they don't all "
            "run at once. Once elected, the leader sends heartbeats so followers stay quiet. To commit a new "
            "log entry, the leader has to wait for every single follower in the cluster to acknowledge it, "
            "otherwise the entry gets rolled back."
        ),
        "notes": """# Raft Consensus Algorithm — Study Notes

## 1. Roles and Terms
A Raft cluster consists of nodes (typically 3, 5, or 7) that are always in one of three states: **Leader**, **Follower**, or **Candidate**. Time is divided into numbered **Terms** (logical clocks). At most one leader can be elected in a given term.

## 2. Randomized Leader Election
All nodes start as Followers. If a Follower stops receiving periodic **AppendEntries heartbeats** from the Leader before its **election timeout** expires (typically randomized between 150ms and 300ms), it assumes the leader crashed, increments the current term, transitions to Candidate, votes for itself, and sends **RequestVote** RPCs to peers. Randomized timeouts prevent perpetual **split votes** where candidates keep tying.

## 3. Majority Quorum (Not All Nodes!)
A Candidate wins the election as soon as it receives votes from a **strict majority** of nodes in the cluster (`floor(N/2) + 1`, e.g., 3 out of 5). Raft explicitly does **not** require all nodes to respond; up to `floor((N-1)/2)` nodes can be crashed or partitioned and the cluster still makes progress.

## 4. Log Replication and Commitment
All client writes go through the Leader. The Leader appends the command to its local log and replicates it via `AppendEntries` RPCs. An entry is considered **committed** once the Leader has replicated it on a **majority quorum** of nodes. Because any two majorities overlap in at least one node, future leaders are guaranteed to contain all committed entries (checked during RequestVote via log term & index comparison).

## 5. Preventing Split-Brain
Even if a network partition isolates an old leader on the minority side, it cannot commit new writes because it cannot gather a majority quorum. Meanwhile, the majority partition elects a new leader in a higher term. When the partition heals, the old leader sees the higher term number and immediately steps down to Follower.
""",
    },
    {
        "id": "transformer-attention",
        "title": "Transformer Self-Attention",
        "subtitle": "Queries, keys, values, scaling by sqrt(d_k), and causal masking",
        "estimated_minutes": 4,
        "starter_attempt": (
            "Self-attention lets each token look at other tokens in the sentence. Every token makes a Query, "
            "Key, and Value vector. You multiply Queries and Keys to get attention weights, run softmax, and "
            "multiply by Values. I think you divide by sqrt(d_k) just to make the numbers smaller for memory, "
            "and in decoder LLMs you apply causal masking after softmax so tokens don't peek ahead."
        ),
        "notes": """# Transformer Self-Attention — Core Mechanics

## 1. Queries, Keys, and Values (Q, K, V)
Each input token embedding is projected by three learned weight matrices into a **Query** (what this token is looking for), a **Key** (what this token advertises it contains), and a **Value** (the actual information passed along if attended to).

## 2. Why We Divide by sqrt(d_k)
We compute raw compatibility scores with the dot product `Q * K^T`. When the key dimension `d_k` is large, dot products grow large in variance (scaling proportionally to `d_k`). Pushing huge values into `softmax` causes **vanishing gradients** because softmax saturates near 0 or 1. Dividing by `sqrt(d_k)` keeps variance around 1 so gradients stay healthy during training—it is for **gradient stability**, not memory savings.

## 3. Causal Masking Goes BEFORE Softmax
In autoregressive decoder models (like GPT or Gemini decoders), token `i` must only attend to positions `<= i`. To enforce this, future positions (`j > i`) are set to `-infinity` **before** applying `softmax`. Setting them to `-infinity` before softmax makes `exp(-inf) = 0`, ensuring the remaining probabilities over valid past tokens still sum cleanly to 1. Masking after softmax would break probability normalization.

## 4. Multi-Head Attention
Instead of one big attention operation, the model splits `Q, K, V` into `h` smaller **heads** in parallel. Different heads specialize in different relationships—one head might track pronoun-noun coreference while another tracks syntax or long-range code brackets. Their outputs are concatenated and projected back.
""",
    },
    {
        "id": "index-compounding",
        "title": "Index Investing & Risk",
        "subtitle": "Expense ratios, dollar-cost averaging, and sequence-of-returns risk",
        "estimated_minutes": 3,
        "starter_attempt": (
            "Low-cost index funds beat most active funds over time mostly because active managers charge high "
            "fees and rarely outperform consistently. With dollar-cost averaging you invest the same amount "
            "every month regardless of market price, which lowers emotional panic. Wait—I'm fuzzy on whether "
            "a 1% fee difference really matters over 30 years or what sequence-of-returns risk means."
        ),
        "notes": """# Evidence-Based Index Investing — Notes

## 1. Why Low Expense Ratios Compound Massively
An expense ratio is the annual percentage fee a fund charges. A 1.0% fee vs. a 0.05% broad index fee doesn't just cost 0.95% once—it reduces the base that compounds every single year. Over 30 years on a 7% gross return, a 1% annual fee can consume roughly **24% to 28% of your final ending wealth**.

## 2. Dollar-Cost Averaging (DCA)
Investing a fixed dollar amount on a regular schedule (like every paycheck) means your fixed dollars automatically buy **more shares when prices dip** and **fewer shares when prices surge**. Its biggest real-world benefit is behavioral: it removes the temptation to time market tops and bottoms.

## 3. Sequence-of-Returns Risk
During the **accumulation phase** (young earner adding monthly), market crashes early on can actually help because you buy cheap shares. During the **withdrawal phase** (retirement), the *order* of returns matters hugely: a severe 30% crash in years 1–2 of retirement while selling shares to pay living expenses permanently depletes the portfolio so it cannot fully recover even if later years average 10%.

## 4. Liquidity Buffer First
Investing works best when money needed in the next 1–3 years (emergency fund, near-term tuition, rent) stays in cash or high-yield savings rather than equities, preventing forced selling during a downturn.
""",
    },
]
