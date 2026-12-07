---
hide:
  - navigation
  - toc
---

# AgentOpt in action

See how AgentOpt evaluates model assignments and helps you choose a quality-cost trade-off for an agent workflow.

<video controls playsinline preload="metadata" poster="../assets/video/agentopt-cover.png" style="width:100%; aspect-ratio:16/9; border-radius:12px; background:#070e12;" aria-label="AgentOpt walkthrough with a recorded HotpotQA CC-Gittins run">
  <source src="../assets/video/agentopt-demo.mp4" type="video/mp4">
  Your browser does not support embedded video. <a href="../assets/video/agentopt-demo.mp4">Open the MP4 video.</a>
</video>

<small>Video by Yueli He and Yucheng Pan. Thank you for creating this walkthrough.</small>

[Open or download the video](assets/video/agentopt-demo.mp4){ .md-button }

**What you are seeing.** The HotpotQA segment visualizes a recorded AgentOpt run using Cost-Coupled Gittins (CC-Gittins), AgentOpt's core algorithm for multi-objective model recommendation. Its frontier and model assignments come from real evaluation records; the presentation layout is made for the video and is not a recording of the current product interface. Evaluation spend is cumulative search cost; deployment cost is the estimated cost of running a configuration. The video displays deployment cost in USD per 1,000 queries.

[Explore the recorded Pareto frontiers](benchmark-results/frontiers.md){ .md-button .md-button--primary }
[Try AgentOpt](getting-started/quickstart.md){ .md-button }
