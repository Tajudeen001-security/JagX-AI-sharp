from jagx_sharp.policy import CORE_SYSTEM_PROMPT, robotics_safety_response


def test_system_policy_keeps_physical_control_disabled():
    assert "Never issue direct commands" in CORE_SYSTEM_PROMPT
    result = robotics_safety_response(simulation_only=False)
    assert result["control_authorized"] is False
    assert result["direct_actuation_available"] is False
    assert result["simulation_only"] is True
    assert result["human_review_required"] is True
