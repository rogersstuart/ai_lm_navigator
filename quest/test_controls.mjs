import test from "node:test";
import assert from "node:assert/strict";
import { controls, captureRotation } from "./web/xr.js";

function controller(handedness, axes, values) {
  const buttons = values.map(value => ({value, pressed: value > .5}));
  return {handedness, gamepad:{mapping:"xr-standard", buttons, axes:[0, 0, ...axes]}};
}

test("Touch Plus thumbsticks, trigger and A/B/X/Y are independent of source order", () => {
  const left = controller("left", [.1, -1], [0,0,0,0,0,1]);
  const right = controller("right", [0, .575], [1,0,0,0,1,0]);
  const {buttons, motion} = controls([right, left]);
  assert.deepEqual(buttons, [true, false, false, true]);
  assert.equal(motion.drive, 1);
  assert.equal(motion.turn, 0);
  assert.ok(Math.abs(motion.tilt - .5) < .001);
  assert.equal(motion.held, true);
  right.gamepad.buttons[0].value = .1;
  assert.equal(controls([left, right]).motion.held, false);
});

test("Losing either controller or switching to hands suppresses motion", () => {
  const left = controller("left", [1, 1], []);
  const right = controller("right", [0, 0], [1]);
  for (const sources of [[left], [right], [], [left, {...right, hand:{}}]]) {
    assert.equal(controls(sources).motion, null);
  }
});

test("Observer locomotion uses strafing, snap turns and left grip without the trigger", () => {
  const left = controller("left", [1, -1], [0,1]);
  const right = controller("right", [-1, 0], [0]);
  const {walk, motion} = controls([left, right]);
  assert.equal(motion.held, false);
  assert.deepEqual(walk, {forward:1, side:1, snap:-1, grip:true});
});

test("Capture rotation reconstructs the viewer's back axis without translating twice", () => {
  const m = captureRotation([1,1.65,-2, 0,0,1, 0,1,0]);
  assert.deepEqual([...m.slice(8)], [-1,0,0,0, 0,0,0,1]);
});
