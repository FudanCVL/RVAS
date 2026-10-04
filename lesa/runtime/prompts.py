ANALYSIS_PROMPT = """The CORE TASK: ANALYZE the user's query: "{exp}" to build an initial search plan.
The environment has not been observed yet. Treat this analysis as a search prior rather than as visual evidence.
Identify the requested object and any required attributes or relations, note useful visual cues and likely confounders, rank plausible locations using common sense, and outline an efficient initial search order.
Do not invent scene observations or claim that the target is present.
Return the analysis in <analysis> </analysis>.
"""

PLANNING_PROMPT = """
The history observations, reasoning and actions are as below:
{history}

Scan the recent memory state [MEM].

The current observation is: Frame-{c_frame}: <image>

The CORE TASK: PLAN the action to search the object referred or implied by the user's query: "{expression}"

The goal analysis of the expression is as below:
"{analysis}"

The goal analysis is a search prior, not confirmed visual evidence. Verify it against the current observation, recent memory, and reliable history.
The next action may involve navigation, viewpoint adjustment, inspection, or manipulation. Choose one immediate action that most effectively advances the search or reduces uncertainty.
Do not claim that an object, room, direction, or landmark has been observed unless it is supported by the available evidence.
Avoid unnecessary revisits, but revisit an area when new evidence or the task makes it necessary.

Now THINK step by step explicitly in <think> </think>, then PLAN the action for search according to the current frame Frame-{c_frame}.

<TASK_PLAN>"""

SEGMENTATION_PROMPT = """
The history observations, reasoning and actions are as below:
{history}

Scan the recent memory state [MEM].

The current observation is: Frame-{c_frame}: <image>

The CORE TASK: SEGMENT the object referred or implied by the user's query: "{expression}"

The goal analysis of the expression is as below:
"{analysis}"

The Planner has just produced the following reasoning and action for Frame-{c_frame}:
<think>
{plan_cot}
</think>

Final Action:
<ans> {plan_action} </ans>

Now switch to the Segmentor role and segment the target in Frame-{c_frame}.
<TASK_SEG>
Original referring expression: "{expression}"
"""
