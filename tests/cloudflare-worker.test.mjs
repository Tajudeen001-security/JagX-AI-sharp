import test from "node:test";
import assert from "node:assert/strict";
import worker, { __test } from "../cloudflare/worker.js";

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



test("bounded project plan tool is non-executing and allowlisted", () => {
  const plan = __test.runTool("create_project_plan", {
    title: "Test project",
    goal: "Build a harmless project plan for an offline study tool",
    constraints: ["No external services"],
    deliverables: ["Architecture", "Tests"]
  });
  assert.equal(plan.title, "Test project");
  assert.equal(plan.execution, "Not executed. This tool creates a plan only.");
  assert.throws(() => __test.runTool("run_shell", {}), /not in the JagX allowlist/);
});


test("Worker protects model routes and can serve bounded agent mode", async () => {
  const health = await worker.fetch(new Request("https://jagx.test/health"), {});
  assert.equal(health.status, 200);

  const body = JSON.stringify({
    mode: "chat",
    messages: [{ role: "user", content: "Hello JagX" }]
  });
  const unauthorized = await worker.fetch(new Request("https://jagx.test/v1/chat", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body
  }), {});
  assert.equal(unauthorized.status, 401);

  const env = {
    JAGX_API_KEY: "test-secret-with-at-least-32-characters",
    AI: {
      async run(model, input) {
        assert.equal(model, "@cf/qwen/qwen3.8-27b");
        assert.ok(input.messages.some(message => message.role === "system"));
        return { response: "JagX agent response" };
      }
    }
  };
  const agentResponse = await worker.fetch(new Request("https://jagx.test/v1/agent/run", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      authorization: "Bearer test-secret-with-at-least-32-characters"
    },
    body: JSON.stringify({
      mode: "agent",
      messages: [{ role: "user", content: "Explain a safe project plan." }]
    })
  }), env);
  assert.equal(agentResponse.status, 200);
  const data = await agentResponse.json();
  assert.equal(data.mode, "agent");
  assert.equal(data.output, "JagX agent response");
  assert.equal(data.tool_calls, 0);
});
