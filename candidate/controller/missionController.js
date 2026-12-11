import { planRoute } from '../strategies/jointPlanner.js';

function requireSuccess(result) {
  if (!result.ok) throw new Error(`${result.code}: ${result.message}`);
  return result.data;
}

export async function runMission(tools) {
  const env = requireSuccess(tools.scanEnvironment());
  const destination = env.destination;
  const id = destination.targetObjectId;
  const object = requireSuccess(tools.getObjectPose(id));

  function travel(target) {
    const state = requireSuccess(tools.getRobotState());
    const route = planRoute(tools, env, state.joints, target);
    tools.setPlannedPath([state.endEffectorPose.position,
      ...route.map(joints => requireSuccess(tools.computeFK(joints)).tcp.position)]);
    for (const joints of route) requireSuccess(tools.moveJoints(joints, { speedScale: 1 }));
  }

  const [x, y, z] = object.position;
  // A small vertical offset gives the carried module clearance at pickup.
  travel({ position: [x, y, z + 0.008], yaw: object.yaw });
  for (let attempt = 0; ; attempt++) {
    const grasp = tools.closeGripper();
    const gripper = requireSuccess(tools.inspectGripper());
    if (grasp.ok && gripper.holdingObjectId === id) break;
    if (grasp.code !== 'GRIPPER_SLIP_FAULT' || attempt >= 2) {
      requireSuccess(grasp);
      throw new Error(`Gripper did not capture ${id}`);
    }
    requireSuccess(tools.openGripper());
  }

  // Held readings are exact. Cancel the measured grasp offset at placement.
  const held = requireSuccess(tools.getObjectPose(id));
  const tcp = requireSuccess(tools.getRobotState()).endEffectorPose.position;
  const offset = held.position.map((coordinate, i) => coordinate - tcp[i]);
  const release = destination.position.map((coordinate, i) => coordinate - offset[i]);
  release[2] = destination.surfaceZ + held.size[2] / 2 + 0.018 - offset[2];
  travel({ position: release, yaw: object.yaw });
  requireSuccess(tools.openGripper());
  return requireSuccess(tools.getMissionStatus());
}

export default runMission;