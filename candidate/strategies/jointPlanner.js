import { computeJointMoveDuration } from '../../packages/robot-model/index.js';

const moveTime = (from, to) => 0.15 + computeJointMoveDuration(from, to, 1);

export function planRoute(tools, env, start, target) {
  const solve = (pose) => {
    const result = tools.solveIK(pose, { seedJoints: start });
    return result.ok ? result.data.allSolutions.map(solution => solution.joints) : [];
  };
  const clear = (fromJoints, toJoints) => {
    const result = tools.checkCollision({ fromJoints, toJoints });
    return result.ok && !result.data.colliding;
  };

  const goals = solve(target);
  const bestGoal = goals.sort((a, b) => moveTime(start, a) - moveTime(start, b))
    .find(goal => clear(start, goal));
  if (bestGoal) return [bestGoal];
  if (!goals.length) throw new Error('Target has no valid inverse kinematics solution');

  const origin = tools.computeFK(start).data.tcp.position;
  const midpoint = origin.map((coordinate, i) => (coordinate + target.position[i]) / 2);
  const points = [origin, target.position, midpoint];
  const positions = new Map();
  const add = (x, y, z) => {
    const bounds = env.workspace;
    if (x < bounds.xMin || x > bounds.xMax || y < bounds.yMin || y > bounds.yMax
      || z < bounds.zMin || z > bounds.zMax) return;
    positions.set([x, y, z].map(value => value.toFixed(4)).join(','), [x, y, z]);
  };

  // Sample above the endpoints and beside/above each observed obstacle.
  const heights = [0.24, 0.38, 0.52, 0.66, 0.80];
  for (const obstacle of env.obstacles) {
    const [x, y, z] = obstacle.position;
    const [halfX, halfY, halfZ] = obstacle.type === 'cylinder'
      ? [obstacle.radius, obstacle.radius, obstacle.height / 2]
      : obstacle.size.map(dimension => dimension / 2);
    const angle = obstacle.yaw ?? 0;
    const extentX = Math.abs(Math.cos(angle)) * halfX + Math.abs(Math.sin(angle)) * halfY;
    const extentY = Math.abs(Math.sin(angle)) * halfX + Math.abs(Math.cos(angle)) * halfY;
    const top = z + halfZ + 0.10;
    heights.push(top);
    for (const padding of [0.10, 0.22]) {
      for (const dx of [-extentX - padding, 0, extentX + padding]) {
        for (const dy of [-extentY - padding, 0, extentY + padding]) {
          points.push([x + dx, y + dy, top]);
        }
      }
    }
  }
  for (const [x, y] of points) {
    for (const height of heights) add(x, y, height);
  }

  const nodes = [];
  for (const position of positions.values()) {
    for (const joints of solve({ position, yaw: target.yaw })) {
      const result = tools.checkCollision(joints);
      if (result.ok && !result.data.colliding) nodes.push(joints);
    }
  }

  const toGoal = joints => Math.min(...goals.map(goal => computeJointMoveDuration(joints, goal, 1)));
  const waypoints = nodes.map(joints => {
    const exits = goals.map(goal => ({ goal, cost: moveTime(joints, goal) }))
      .sort((a, b) => a.cost - b.cost);
    const entryCost = moveTime(start, joints);
    return { joints, entryCost, exits, bound: entryCost + exits[0].cost };
  }).sort((a, b) => a.bound - b.bound);

  const entries = new Map();
  const exits = new Map();
  function canEnter(waypoint) {
    if (!entries.has(waypoint)) entries.set(waypoint, clear(start, waypoint.joints));
    return entries.get(waypoint);
  }
  function findExit(waypoint) {
    if (!exits.has(waypoint)) {
      exits.set(waypoint, waypoint.exits.find(({ goal }) => clear(waypoint.joints, goal)));
    }
    return exits.get(waypoint);
  }

  let best = null;
  let bestCost = Infinity;
  for (const via of waypoints) {
    if (via.bound >= bestCost) break;
    if (!canEnter(via)) continue;
    const exit = findExit(via);
    if (exit && via.entryCost + exit.cost < bestCost) {
      best = [via.joints, exit.goal];
      bestCost = via.entryCost + exit.cost;
    }
  }

  // The synchronized duration is subadditive in joint deltas. A two-waypoint
  // route costs at least the corresponding one-waypoint bound plus one dispatch.
  // Check swept edges only after the timing lower bound beats the incumbent.
  for (const entry of waypoints) {
    if (entry.bound + 0.15 >= bestCost) break;
    if (!canEnter(entry)) continue;
    for (const via of waypoints) {
      if (via.bound + 0.15 >= bestCost) break;
      if (entry === via) continue;
      const prefix = entry.entryCost + moveTime(entry.joints, via.joints);
      if (prefix + via.exits[0].cost >= bestCost) continue;
      const exit = findExit(via);
      if (!exit || prefix + exit.cost >= bestCost || !clear(entry.joints, via.joints)) continue;
      best = [entry.joints, via.joints, exit.goal];
      bestCost = prefix + exit.cost;
    }
  }
  if (best) return best;

  // Search the roadmap when the route needs multiple waypoints.
  const pending = new Map([[start, { cost: 0, path: [] }]]);
  const visited = new Set();
  while (pending.size) {
    const [from, route] = [...pending].reduce((best, entry) =>
      entry[1].cost + toGoal(entry[0]) < best[1].cost + toGoal(best[0]) ? entry : best);
    pending.delete(from);
    const goal = goals.find(goal => clear(from, goal));
    if (goal) return [...route.path, goal];
    visited.add(from);
    for (const to of nodes) {
      if (visited.has(to)) continue;
      const cost = route.cost + moveTime(from, to);
      if (cost >= (pending.get(to)?.cost ?? Infinity) || !clear(from, to)) continue;
      pending.set(to, { cost, path: [...route.path, to] });
    }
  }
  throw new Error('No collision-free route through the sampled poses');
}
