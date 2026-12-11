import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { performance } from 'node:perf_hooks';
import { loadScenario, REPO_ROOT } from '../../cli/scenarios.js';
import { createRobotTools } from '../../packages/robot-tools/index.js';
import { SimulationEngine } from '../../packages/simulation-engine/index.js';
import { runMission } from '../controller/missionController.js';

const revision = process.argv[2] ?? '9a334c5';
const read = path => execFileSync('git', ['show', `${revision}:${path}`], {
  cwd: REPO_ROOT, encoding: 'utf8',
});
const moduleUrl = source => 'data:text/javascript;base64,' + Buffer.from(source).toString('base64');
const modelUrl = new URL('../../packages/robot-model/index.js', import.meta.url).href;
const previousPlanner = moduleUrl(read('candidate/strategies/jointPlanner.js')
  .replace('../../packages/robot-model/index.js', modelUrl));
const previous = await import(moduleUrl(read('candidate/controller/missionController.js')
  .replace('../strategies/jointPlanner.js', previousPlanner)));

const scenarios = [
  'baseline', 'obstacle_barrier', 'obstacle_pillar_shifted',
  'obstacle_inner_block', 'efficiency_corridor', 'soak_test_fault',
];

async function measure(controller, scenario, seed) {
  const tools = createRobotTools(new SimulationEngine(scenario, { seed }));
  const check = tools.checkCollision;
  let sweeps = 0;
  let planningMs = 0;
  for (const method of ['moveJoints', 'closeGripper', 'openGripper']) {
    const execute = tools[method];
    tools[method] = (...args) => {
      const start = performance.now();
      try {
        return execute(...args);
      } finally {
        planningMs -= performance.now() - start;
      }
    };
  }
  tools.checkCollision = (config, ...args) => {
    if (config.fromJoints) sweeps++;
    return check(config, ...args);
  };
  const start = performance.now();
  const result = await controller(tools);
  planningMs += performance.now() - start;
  assert.ok(result.success, `${scenario.id}, seed ${seed}: ${result.reason}`);
  assert.equal(result.metrics.collisionCount, 0);
  assert.equal(result.metrics.constraintViolationCount, 0);
  return { planningMs, sweeps, simTime: result.metrics.simTime };
}

const mean = (rows, key) => rows.reduce((sum, row) => sum + row[key], 0) / rows.length;
const summary = rows => Object.fromEntries(['planningMs', 'sweeps', 'simTime']
  .map(key => [key, Number(mean(rows, key).toFixed(4))]));
const rows = [];
const aggregate = { before: [], after: [] };
for (const id of scenarios) {
  const scenario = loadScenario(id);
  const before = [], after = [];
  // Warm up both implementations and alternate execution order for measured pairs.
  await measure(previous.runMission, scenario, 42);
  await measure(runMission, scenario, 42);
  for (const seed of [42, 77, 100, 101]) {
    if (seed % 2) {
      after.push(await measure(runMission, scenario, seed));
      before.push(await measure(previous.runMission, scenario, seed));
    } else {
      before.push(await measure(previous.runMission, scenario, seed));
      after.push(await measure(runMission, scenario, seed));
    }
    assert.ok(after.at(-1).simTime <= before.at(-1).simTime,
      `${id}, seed ${seed}: simulated cycle time regressed`);
  }
  aggregate.before.push(...before);
  aggregate.after.push(...after);
  rows.push({ scenario: id, before: summary(before), after: summary(after) });
}
console.log(JSON.stringify({ against: revision, runsPerVersion: 24, rows,
  aggregate: { before: summary(aggregate.before), after: summary(aggregate.after) } }, null, 2));
