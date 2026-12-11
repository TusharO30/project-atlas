# Level 1 engineering answers

1. I used JavaScript and the simulator's inverse kinematics tool. The planner tries a direct swept joint move, then searches candidate poses generated above the endpoints and around the measured obstacles.
2. Swept collision checking mattered most. Clear TCP endpoints can still leave a forearm or the carried payload crossing an obstacle while the joints interpolate.
3. The seed-77 run executes a failed grasp followed by an open and a successful retry. I use the measured XY position directly for pickup, then cancel the exact held-object offset at placement.
4. The custom scenario combines an offset tall cylinder and a rotated low guard. A tight opening between obstacles could fall between the sampled poses. The direct CLI report named offset_column_and_guard and verified zero collisions and violations at seed 42.
