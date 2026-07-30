import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import {
  applyVelocityKey,
  buildTargetVelocityTrajectory,
  decodeNormalizedRootVelocity,
  normalizeVelocityKey,
  packTargetVelocityConditions,
} from '../../site/infinite_demo/target_velocity.js';

const close = (actual, expected, tolerance = 1e-7) => {
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `${actual} != ${expected} (tol=${tolerance})`,
  );
};

test('original keyboard speed and 30-degree turn semantics', () => {
  assert.equal(normalizeVelocityKey('T'), 'toggle');
  assert.equal(normalizeVelocityKey('ArrowUp'), 'faster');
  assert.equal(normalizeVelocityKey('x'), null);

  const faster = applyVelocityKey([0, 0], 'ArrowUp');
  close(faster.x, 0);
  close(faster.z, 0.2);
  const right = applyVelocityKey(faster, 'ArrowRight');
  close(right.x, -0.1);
  close(right.z, Math.sqrt(3) * 0.1);
  const left = applyVelocityKey(faster, 'ArrowLeft');
  close(left.x, 0.1);
  close(left.z, Math.sqrt(3) * 0.1);
  const stopped = applyVelocityKey([0.05, 0], 'ArrowDown');
  close(stopped.x, 0);
  close(stopped.z, 0);
  const clamped = applyVelocityKey([5, 5], 'ArrowUp');
  assert.equal(clamped.x, 5);
  assert.equal(clamped.z, 5);
});

test('target initialization decodes the raw normalized root velocity feature', () => {
  const frame = new Float32Array(330);
  const mean = new Float32Array(330);
  const std = new Float32Array(330).fill(1);
  frame[245] = 2;
  frame[247] = -3;
  mean[245] = 0.25;
  mean[247] = -0.5;
  std[245] = 0.5;
  std[247] = 0.25;
  assert.deepEqual(
    decodeNormalizedRootVelocity({
      motionFrame: frame,
      motionMean: mean,
      motionStd: std,
      startIndex: 245,
    }),
    { x: 1.25, z: -1.25 },
  );
});

test('two-second transition integrates exact +10/+20/+30/+40 goals', () => {
  const trajectory = buildTargetVelocityTrajectory({
    currentFrame: 0,
    currentRoot: [1, -2],
    currentVelocity: [0, 0],
    targetVelocity: [0, 0.2],
    fps: 20,
  });
  assert.equal(trajectory.transitionFrames, 40);
  assert.deepEqual(trajectory.goals.map((goal) => goal.frame), [10, 20, 30, 40]);
  const expectedZ = [-1.98625, -1.9475, -1.88375, -1.795];
  trajectory.goals.forEach((goal, index) => {
    close(goal.x, 1);
    close(goal.z, expectedZ[index], 1e-10);
    close(goal.headingAngle, Math.PI / 2);
  });

  const moving = buildTargetVelocityTrajectory({
    currentFrame: 7,
    currentRoot: [1, -2],
    currentVelocity: [1, 0],
    targetVelocity: [0, 0.2],
    fps: 20,
  });
  assert.deepEqual(moving.goals.map((goal) => goal.frame), [17, 27, 37, 47]);
  const expectedX = [1.43125, 1.7375, 1.91875, 1.975];
  moving.goals.forEach((goal, index) => close(goal.x, expectedX[index], 1e-10));
});

test('path and normalized heading feeds are aligned and window-clipped', async () => {
  const manifest = JSON.parse(
    await readFile(new URL('../../site/infinite_demo/manifest.json', import.meta.url), 'utf8'),
  );
  const trajectory = buildTargetVelocityTrajectory({
    currentFrame: 0,
    currentRoot: [1, -2],
    currentVelocity: [0, 0],
    targetVelocity: [0, 0.2],
    fps: 20,
  });
  const packed = packTargetVelocityConditions({
    enabled: true,
    useHeading: true,
    goals: trajectory.goals,
    historyStart: 0,
    historyLength: 0,
    pathFrames: 64,
    translation: [0, 0],
    rootMean: manifest.root_stats.mean,
    rootStd: manifest.root_stats.std_eps,
  });
  assert.equal(packed.pathCondition.length, 192);
  assert.equal(packed.headingCondition.length, 192);
  assert.equal(
    [...packed.pathCondition].filter((_, index) => index % 3 === 2 && _ > 0.5).length,
    4,
  );
  assert.equal(
    [...packed.headingCondition].filter((_, index) => index % 3 === 2 && _ > 0.5).length,
    4,
  );
  for (const frame of [10, 20, 30, 40]) {
    const base = frame * 3;
    close(
      packed.headingCondition[base],
      (0 - manifest.root_stats.mean[3]) / manifest.root_stats.std_eps[3],
      1e-6,
    );
    close(
      packed.headingCondition[base + 1],
      (1 - manifest.root_stats.mean[4]) / manifest.root_stats.std_eps[4],
      1e-6,
    );
    assert.equal(packed.headingCondition[base + 2], 1);
  }

  const clipped = packTargetVelocityConditions({
    enabled: true,
    useHeading: false,
    goals: trajectory.goals,
    historyStart: 12,
    historyLength: 4,
    pathFrames: 20,
    translation: [0, 0],
    rootMean: manifest.root_stats.mean,
    rootStd: manifest.root_stats.std_eps,
  });
  assert.deepEqual(
    [...clipped.pathCondition]
      .map((value, index) => (index % 3 === 2 && value > 0.5 ? Math.floor(index / 3) : null))
      .filter((value) => value !== null),
    [8, 18],
  );
  assert.ok(clipped.headingCondition.every((value) => value === 0));

  const disabled = packTargetVelocityConditions({
    enabled: false,
    goals: trajectory.goals,
    historyStart: 0,
    historyLength: 0,
    pathFrames: 64,
  });
  assert.ok(disabled.pathCondition.every((value) => value === 0));
  assert.ok(disabled.headingCondition.every((value) => value === 0));
});

test('deep frontend actually imports target velocity and feeds heading_condition', async () => {
  const [source, html] = await Promise.all([
    readFile(new URL('../../site/infinite_demo/demo.js', import.meta.url), 'utf8'),
    readFile(new URL('../../site/infinite_demo.html', import.meta.url), 'utf8'),
  ]);
  assert.match(source, /from '\.\/target_velocity\.js'/);
  assert.match(source, /feeds\.heading_condition = floatTensor\(\s*controlConditions\.headingCondition/);
  assert.match(source, /window\.addEventListener\('keydown', onKeyboardDown\)/);
  assert.match(html, /id="target-velocity-button"/);
  assert.match(html, /data-velocity-key="ArrowUp"/);
});
