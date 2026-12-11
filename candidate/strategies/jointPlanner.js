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
  const reachable = nodes.filter(via => clear(start, via));
  const finishable = nodes.flatMap(via => {
    const goal = [...goals].sort((a, b) => moveTime(via, a) - moveTime(via, b))
      .find(goal => clear(via, goal));
    return goal ? [{ via, goal, cost: moveTime(via, goal) }] : [];
  });
  const entrySet = new Set(reachable);
  let best = null;
  let bestCost = Infinity;
  for (const { via, goal, cost } of finishable) {
    const total = moveTime(start, via) + cost;
    if (entrySet.has(via) && total < bestCost) {
      best = [via, goal];
      bestCost = total;
    }
  }
  // A second waypoint can pay for itself when it avoids an expensive branch flip.
  const alternatives = [];
  for (const entry of reachable) {
    const entryCost = moveTime(start, entry);
    for (const { via, goal, cost } of finishable) {
      const total = entryCost + moveTime(entry, via) + cost;
      if (via !== entry && total < bestCost) alternatives.push({ entry, via, goal, total });
    }
  }
  alternatives.sort((a, b) => a.total - b.total);
  for (const { entry, via, goal } of alternatives) {
    if (clear(entry, via)) return [entry, via, goal];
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
