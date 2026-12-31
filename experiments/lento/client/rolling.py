"""V4 rolling horizon for the isolated simulator. Single planner, independent executor."""


RULES = """
V6 MANDATORY TWO-ACTION PLAN. This replaces earlier queue-length and KEEP advice.
Submit ONE Python cell containing TWO successive robot actions whenever idle. Do not stop after
the first action. Write A and then B as separate top-level statements. If B depends on A, use
a conditional second statement referencing A's actual receipt. For example, when appropriate:
r = robo.move_delta(dxyz=calculated_displacement, gripper=-1)
if r['result']['status'] == 'completed':
    r = robo.set_gripper(gripper=1, steps=20)
This is syntax only. Substitute concrete values based on evidence for calculated_displacement. Never close above the object.
The executor discards pending actions on failure. Do not invent success. Re-evaluate after failure.
When an action is already running it counts as step one. Check it against current evidence
and, if there is no pending successor, write step two as ordinary Python, guarded if necessary.
Continuous reviews may occur several times per action. KEEP a valid pending second step. Never append a third step.
Never repeat the running action. If the queue already contains the second step, KEEP it unless
unsafe. Keep only when no safe continuation can be specified even conditionally. Never KEEP idle.
Finish alone on termination. Respect the remaining actual action budget.
Prefer the existing @T id
for the same physical feature, changing offset only when appropriate. The perception loop
tracks it independently. A different physical point needs its own description.
Only when C is unsafe without B's outcome, use KEEP and wait for that receipt.
If B is unsafe, use INTERRUPT alone for a live
translation; plan during braking when prompted, otherwise after confirmed stop. Never undo a gripper command by replaying it.
When the task is complete use finish alone. No KEEP when idle. An idle first action on a complete line may start immediately.
"""
