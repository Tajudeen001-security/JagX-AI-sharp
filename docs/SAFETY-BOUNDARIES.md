# Safety boundaries

JagX AI Sharp is designed for useful engineering and real-world assistance without turning a conversational model into an unchecked controller.

## Physical systems

The current API has no endpoint that can send movement, steering, motor, flight, or actuator commands. The robotics route returns a proposal for simulation and qualified review only.

Before any future hardware integration, require all of the following:

- A separately deployed hardware gateway with device identity and least-privilege permissions.
- Explicit pairing and consent for each device and each session.
- A physically independent emergency stop and fail-safe state.
- Geofencing, speed/force/temperature limits, watchdogs, and loss-of-communication handling.
- Simulation, hardware-in-the-loop, staged field trials, and independent safety review.
- A human operator with a clear override path.
- Immutable audit records and a way to revoke credentials immediately.

The language model must never be the only safety controller. Deterministic, independently validated control systems must enforce safety constraints.

## Vehicles and autonomy

The project may support lawful civilian autonomy research such as mobility, warehouse movement, agriculture, inspection, and delivery. Begin with simulation, recorded sensor data, and closed test environments. Production vehicle control is outside the scope of this starter.

A language model may explain a scene or produce a test plan; it should not replace validated perception, localization, planning, braking, steering, or collision-avoidance systems.

## Public-sector and military contexts

Appropriate non-lethal support areas include logistics, equipment maintenance, translation, accessibility, education, training simulations, disaster response, infrastructure inspection, and emergency communications.

This project will not implement autonomous weapon control, target selection, fire control, lethal engagement recommendations, or combat decision automation.

## Human and data safety

- Camera and microphone are off until a user starts a session.
- Do not record or retain by default.
- Identify uncertainty in image interpretation, especially for people, identity, health, and safety-related judgments.
- Keep sensitive data out of prompts and logs unless necessary and authorized.
- Require human review in medical, legal, financial, public-safety, and other high-impact contexts.
- Test prompt injection and tool misuse at every integration boundary.


## Embodied AI and robot integration requirements

Any robot or vehicle integration must use a layered controller. The language model may interpret instructions, summarize sensor observations, choose from approved skills and monitor outcomes. A separate deterministic controller must own motor loops, braking, steering, joint control, flight stabilization, collision constraints and emergency stopping.

Before hardware is connected:
- Maintain a signed hardware capability manifest, device identity, firmware/model versions and calibrated sensor inventory.
- Use typed skill/action APIs with preconditions, bounded workspace, speed/force/torque/time limits, expiry and abort state. Reject raw, arbitrary actuator commands.
- Use independent watchdogs and emergency stop, geofencing, collision prevention, safe stop on stale/conflicting sensors and a human override.
- Conduct simulation, hardware-in-the-loop tests, supervised trials and independent hazard review for the specific robot and environment.
- Require explicit operator authorization for each device/session and separate approvals for higher-risk tasks.
- Log observation provenance, planned actions, approved actions, controller outcomes, interventions and faults.
- Never allow an agent, prompt, tool result or downloaded skill to modify safety limits or disable safety systems.

For drones, vehicles, humanoids and industrial machinery, use only lawful civilian research and deployments under applicable regulation. No weaponization, autonomous targeting or lethal decision automation.
