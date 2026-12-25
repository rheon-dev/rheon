# After "Done: 1097 and 1105": PLAN 1115, `ordinal`'s undone step

You found by reading that `ordinal`'s step sets its pull to 0 before its factor is tried, so that a failed factor and an undone step both lose the decay. File it as PLAN task 1115 and cure it as you cured 1105.

- Test first, on a stream that reaches each of the two: the row leaves the model equal to one whose step was never tried, on each side of the condition.
- Look at every other model with a pull or a held decay that a step may undo or refuse (`grep` for it: `glm`, `tobit`, `multinomial`, `ftrl`, `fm`) and say for each, by line, whether it has the fault. Cure those that have it the same way; stop with a "Question:" if one needs a saved field.
- An ordinary stream's outputs must not move by a bit, and no fixture may move.
- CHANGELOG entry; `quick.sh --extended` and the lints on the last commit. Delete this file in the commit "Done: 1115". Push at least every 30 minutes, to this branch only.
