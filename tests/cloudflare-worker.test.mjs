import test from "node:test";
import assert from "node:assert/strict";
import { __test } from "../cloudflare/worker.js";

test("calculator supports precedence, parentheses and powers", () => {
  assert.equal(__test.safeCalculate("2 + 3 * (4 - 1) ^ 2").result, 29);
});

test("calculator rejects division by zero and code-like input", () => {
  assert.throws(() => __test.safeCalculate("1 / 0"), /Division by zero/);
  assert.throws(() => __test.safeCalculate("globalThis.process"), /Unsupported character/);
});

test("calculator rejects excessive expressions", () => {
  assert.throws(() => __test.safeCalculate("9 ^ 999"), /Exponent is outside/);
});

test("image validation accepts only supported base64 data URLs", () => {
  assert.equal(__test.validImageDataUrl("data:image/png;base64,aGVsbG8="), false);
  assert.equal(__test.validImageDataUrl("https://example.com/image.png"), false);
});

test("capability manifest does not claim unimplemented access", () => {
  const features = __test.capabilities().features;
  assert.equal(features.image_input, true);
  assert.equal(features.web_research, false);
  assert.equal(features.audio_input, false);
  assert.equal(features.video_input, false);
  assert.equal(features.direct_device_control, false);
});
