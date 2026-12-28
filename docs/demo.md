---
hide:
  - navigation
  - toc
---

# AgentOpt in action

Follow one recorded search from setting up a benchmark to inspecting a planner and solver. The video includes English and Chinese captions.

<video id="walkthrough" controls playsinline preload="metadata" poster="../assets/video/agentopt-cover.png" style="width:100%; aspect-ratio:16/9; border-radius:12px; background:#070e12;" aria-label="AgentOpt walkthrough with a recorded HotpotQA CC-Gittins run">
  <source src="../assets/video/agentopt-demo.mp4" type="video/mp4">
  Your browser does not support embedded video. <a href="../assets/video/agentopt-demo.mp4">Open the MP4 video.</a>
</video>

<small>Video by Yueli He and Yucheng Pan. Thank you for creating this walkthrough.</small>

[Open or download the video](assets/video/agentopt-demo.mp4){ .md-button }

## Jump to a chapter

<div class="ao-chapters">
<button type="button" data-seek="0"><span>0:00</span>Define the workflow and roles</button>
<button type="button" data-seek="18"><span>0:18</span>Prepare examples and a scorer</button>
<button type="button" data-seek="30"><span>0:30</span>Follow the HotpotQA task</button>
<button type="button" data-seek="43"><span>0:43</span>Replay 100 planner–solver combinations</button>
<button type="button" data-seek="54"><span>0:54</span>Inspect the estimated frontier</button>
</div>

## What the replay shows

CC-Gittins compares ten planners and ten solvers on 200 questions. Each point estimates the quality and cost of a complete assignment. The replay uses recorded evaluations and makes no new model calls.

**Evaluation spend** accumulates as the search runs. **Deployment cost** estimates what it costs to serve 1,000 queries. The video uses a custom presentation layout. [See the current desktop controls](getting-started/your-benchmark.md#watch-the-estimated-pareto-frontier).

[Explore recorded results](benchmark-results/frontiers.md){ .md-button .md-button--primary }
[Try AgentOpt](getting-started/index.md){ .md-button }
