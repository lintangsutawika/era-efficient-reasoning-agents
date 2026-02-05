from era.rewards import reward

@reward("patch_reward")
def resolve_reward(
    patch,
    instance,
    **kwargs
    ):

    if patch.startswith("diff --git"):
        reward = 1
    else:
        reward = 0

    return reward