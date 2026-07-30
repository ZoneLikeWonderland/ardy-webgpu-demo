export const TARGET_VELOCITY_DEFAULTS = Object.freeze({
  speedStep: 0.2,
  turnRadians: Math.PI / 6,
  componentLimit: 5,
  transitionSeconds: 2,
  updateIntervalFrames: 4,
  goalIntervalFrames: 10,
  arrowScale: 0.25,
  arrowVisibilityThreshold: 0.1,
});

function finiteNumber(value, name) {
  const number = Number(value);
  if (!Number.isFinite(number)) throw new TypeError(`${name} 必须是 finite number`);
  return number;
}

function finitePair(value, name) {
  if (Array.isArray(value) || ArrayBuffer.isView(value)) {
    return {
      x: finiteNumber(value[0], `${name}[0]`),
      z: finiteNumber(value[1], `${name}[1]`),
    };
  }
  return {
    x: finiteNumber(value?.x, `${name}.x`),
    z: finiteNumber(value?.z, `${name}.z`),
  };
}

function positiveNumber(value, name) {
  const number = finiteNumber(value, name);
  if (number <= 0) throw new RangeError(`${name} 必须大于 0`);
  return number;
}

function clamp(value, minimum, maximum) {
  return Math.max(minimum, Math.min(maximum, value));
}

export function normalizeVelocityKey(key) {
  if (typeof key !== 'string') return null;
  if (key.toLowerCase() === 't') return 'toggle';
  if (key === 'ArrowUp') return 'faster';
  if (key === 'ArrowDown') return 'slower';
  if (key === 'ArrowLeft') return 'turn-left';
  if (key === 'ArrowRight') return 'turn-right';
  return null;
}

export function decodeNormalizedRootVelocity({ motionFrame, motionMean, motionStd, startIndex }) {
  const index = Math.round(finiteNumber(startIndex, 'startIndex'));
  if (
    index < 0
    || !motionFrame
    || !motionMean
    || !motionStd
    || motionFrame.length <= index + 2
    || motionMean.length <= index + 2
    || motionStd.length <= index + 2
  ) {
    throw new RangeError('root velocity feature range 无效');
  }
  return {
    x: finiteNumber(motionFrame[index], 'motionFrame[vx]')
      * positiveNumber(motionStd[index], 'motionStd[vx]')
      + finiteNumber(motionMean[index], 'motionMean[vx]'),
    z: finiteNumber(motionFrame[index + 2], 'motionFrame[vz]')
      * positiveNumber(motionStd[index + 2], 'motionStd[vz]')
      + finiteNumber(motionMean[index + 2], 'motionMean[vz]'),
  };
}

/** Match interactive_demo/camera.py exactly, including per-component clamp. */
export function applyVelocityKey(
  velocity,
  key,
  {
    speedStep = TARGET_VELOCITY_DEFAULTS.speedStep,
    turnRadians = TARGET_VELOCITY_DEFAULTS.turnRadians,
    componentLimit = TARGET_VELOCITY_DEFAULTS.componentLimit,
  } = {},
) {
  let { x, z } = finitePair(velocity, 'velocity');
  const action = normalizeVelocityKey(key);
  const step = positiveNumber(speedStep, 'speedStep');
  const turn = positiveNumber(turnRadians, 'turnRadians');
  const limit = positiveNumber(componentLimit, 'componentLimit');
  const magnitude = Math.hypot(x, z);

  if (action === 'faster') {
    if (magnitude < 1e-6) {
      x = 0;
      z = step;
    } else {
      const scale = (magnitude + step) / magnitude;
      x *= scale;
      z *= scale;
    }
  } else if (action === 'slower') {
    const nextMagnitude = Math.max(0, magnitude - step);
    if (magnitude > 1e-6) {
      if (nextMagnitude < 1e-6) {
        x = 0;
        z = 0;
      } else {
        const scale = nextMagnitude / magnitude;
        x *= scale;
        z *= scale;
      }
    }
  } else if (action === 'turn-left' || action === 'turn-right') {
    // The original labels +30 degrees as clockwise for ArrowRight and -30
    // degrees as counter-clockwise for ArrowLeft in its XZ convention.
    const angle = action === 'turn-right' ? turn : -turn;
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    const rotatedX = cosine * x - sine * z;
    const rotatedZ = sine * x + cosine * z;
    x = rotatedX;
    z = rotatedZ;
  }

  return {
    x: clamp(x, -limit, limit),
    z: clamp(z, -limit, limit),
    action,
  };
}

/**
 * Reproduce the original two-second keyboard trajectory. The returned goals
 * are sparse (+10/+20/+30/+40 at 20 FPS), while positions are integrated at
 * every frame exactly as interactive_demo/gen_constraints.py does.
 */
export function buildTargetVelocityTrajectory({
  currentFrame,
  currentRoot,
  currentVelocity,
  targetVelocity,
  fps,
  transitionSeconds = TARGET_VELOCITY_DEFAULTS.transitionSeconds,
  goalIntervalFrames = TARGET_VELOCITY_DEFAULTS.goalIntervalFrames,
}) {
  const frame = Math.max(0, Math.round(finiteNumber(currentFrame, 'currentFrame')));
  const root = finitePair(currentRoot, 'currentRoot');
  const initialVelocity = finitePair(currentVelocity, 'currentVelocity');
  const target = finitePair(targetVelocity, 'targetVelocity');
  const framesPerSecond = positiveNumber(fps, 'fps');
  const seconds = positiveNumber(transitionSeconds, 'transitionSeconds');
  const interval = Math.max(1, Math.round(positiveNumber(goalIntervalFrames, 'goalIntervalFrames')));
  const transitionFrames = Math.max(1, Math.trunc(framesPerSecond * seconds));
  let x = root.x;
  let z = root.z;
  const goals = [];

  for (let offset = 1; offset <= transitionFrames; offset += 1) {
    const alpha = offset / transitionFrames;
    const velocityX = (1 - alpha) * initialVelocity.x + alpha * target.x;
    const velocityZ = (1 - alpha) * initialVelocity.z + alpha * target.z;
    x += velocityX / framesPerSecond;
    z += velocityZ / framesPerSecond;
    if (offset % interval === 0) {
      goals.push({
        source: 'target_velocity',
        frame: frame + offset,
        offset,
        x,
        z,
        velocityX,
        velocityZ,
        headingAngle: Math.atan2(velocityZ, velocityX),
      });
    }
  }
  return { transitionFrames, goals };
}

/** Pack student path/heading feeds for target-velocity goals. */
export function packTargetVelocityConditions({
  enabled = true,
  useHeading = true,
  goals,
  historyStart,
  historyLength,
  pathFrames,
  translation,
  rootMean,
  rootStd,
}) {
  const frameCount = Math.max(1, Math.round(positiveNumber(pathFrames, 'pathFrames')));
  const pathCondition = new Float32Array(frameCount * 3);
  const headingCondition = new Float32Array(frameCount * 3);
  if (!enabled) return { pathCondition, headingCondition };

  const start = Math.round(finiteNumber(historyStart, 'historyStart'));
  const length = Math.max(0, Math.round(finiteNumber(historyLength, 'historyLength')));
  const historyEnd = start + length - 1;
  const windowEnd = start + frameCount - 1;
  const center = finitePair(translation, 'translation');
  if (!rootMean || !rootStd || rootMean.length < 5 || rootStd.length < 5) {
    throw new RangeError('rootMean/rootStd 至少需要 5 个 root features');
  }
  const stdX = positiveNumber(rootStd[0], 'rootStd[0]');
  const stdZ = positiveNumber(rootStd[2], 'rootStd[2]');
  const stdCos = positiveNumber(rootStd[3], 'rootStd[3]');
  const stdSin = positiveNumber(rootStd[4], 'rootStd[4]');

  for (const goal of goals || []) {
    const goalFrame = Math.round(finiteNumber(goal.frame, 'goal.frame'));
    if (goalFrame <= historyEnd || goalFrame > windowEnd || goalFrame < start) continue;
    const localFrame = goalFrame - start;
    const base = localFrame * 3;
    const goalX = finiteNumber(goal.x, 'goal.x');
    const goalZ = finiteNumber(goal.z, 'goal.z');
    pathCondition[base] = ((goalX - center.x) - finiteNumber(rootMean[0], 'rootMean[0]')) / stdX;
    pathCondition[base + 1] = ((goalZ - center.z) - finiteNumber(rootMean[2], 'rootMean[2]')) / stdZ;
    pathCondition[base + 2] = 1;
    if (useHeading) {
      const angle = finiteNumber(goal.headingAngle, 'goal.headingAngle');
      headingCondition[base] = (Math.cos(angle) - finiteNumber(rootMean[3], 'rootMean[3]')) / stdCos;
      headingCondition[base + 1] = (Math.sin(angle) - finiteNumber(rootMean[4], 'rootMean[4]')) / stdSin;
      headingCondition[base + 2] = 1;
    }
  }
  return { pathCondition, headingCondition };
}
