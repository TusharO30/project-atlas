# ATLAS-6R shift handover

Start with [the controller](../controller/missionController.js) and [the route planner](../strategies/jointPlanner.js). The controller reads current station and object poses, verifies the grasp, reopens after a transient slip, and computes the release position from the measured held-object offset. The planner checks the full swept trajectory for every executed joint move.

## Verified facts

| Fact | Evidence |
| --- | --- |
| The wrist center to TCP offset is 0.14 m. EM-01 is 80 mm tall. Swept collision checks include the arm, gripper, and carried module's oriented box. | [Shift Alpha](../../assessment/level-02/shift-records/01_shift_alpha_log.md), [robot model](../../packages/robot-model/index.js), [collision engine](../../packages/collision-engine/index.js) |
| Valid speedScale is 0.05 through 1.0, inclusive. Each movement has 0.15 s overhead. | [REC-02 measured rejection of 1.2](../../assessment/level-02/shift-records/02_experiment_speed_cap.json), [robot model](../../packages/robot-model/index.js), [simulation engine](../../packages/simulation-engine/index.js) |
| The grasp window is 32 mm XY and 28 mm Z. A drop greater than 45 mm above the object's resting center triggers UNSAFE_DROP_HEIGHT. | [Robot model](../../packages/robot-model/index.js), [simulation engine](../../packages/simulation-engine/index.js) |
| IK can produce several valid configurations. The raw solver sorts by distance to the seed and uses home joints when the caller omits it. The JS tools wrapper supplies current joints by default. The controller explicitly seeds from the start of each leg and checks alternate branches. | [REC-03](../../assessment/level-02/shift-records/03_experiment_ik_flip.md), [kinematics](../../packages/kinematics/index.js), [tool adapter](../../packages/robot-tools/index.js) |
| MC-412 raised the former 0.28 m partition to 0.42 m and shifted Station B +40 mm along Y. The public soak scenario configures 10 mm unheld pose uncertainty. MC-412 reports a workcell bound of up to 12 mm. | [MC-412](../../assessment/level-02/shift-records/04_maintenance_change_order.txt), [soak scenario](../../scenarios/public/soak_test_fault.json) |
| REC-06 recorded GRIPPER_SLIP_FAULT on close attempt 1. Opening the empty gripper and reclosing succeeded with 9.4 mm XY error, inside the grasp window. | [REC-06](../../assessment/level-02/shift-records/06_raw_fault_trace.json) |

## Outdated or contradicted claims

- Shift Alpha's 0.36 m overflight rule is obsolete after MC-412. Full link and payload sweeps establish clearance at runtime.
- REC-02 and the Shift Beta note infer a 0.80 speed cap from a rejected 1.2 command. The enforced maximum is 1.0.
- Shift Beta's IK diagnosis conflicts with REC-06. The motion completed and the close tool reported the injected slip code. The controller now performs the open-and-retry sequence flagged in MC-412 and REC-07.

## Next shift

- Run `node cli/sim.js --scenario soak_test_fault --seed 77` to exercise the REC-06 sequence. Inspect the execution log for the failed close, successful open and retry, and final placement. The controller removes measured held-object offset before release, addressing REC-07's placement question.
- Re-run the six-scenario comparison before tuning routing. Use the supplied custom scenario as a starting point for REC-07's combined stress case with shifted stations, intersecting obstacle constraints, and noise.
- Keep the workcell geometry dynamic. The finite roadmap can miss a feasible route through a corridor between sampled poses.
