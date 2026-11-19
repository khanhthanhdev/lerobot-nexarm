# ACT with camera masking

`--policy.type=act_mask` is LeRobot's ACT with options to mask chosen cameras and to shrink the camera input. All of them default to off, and then the policy is upstream ACT. It is the policy of the occlusion experiment [261116-act-occlusion-masking](../../experiments/261116-act-occlusion-masking/README.md): when the arm hides the gripper from the front and top cameras, only the wrist camera sees it.

| Option                                                                               | What it does                                                                                                                                                                                           |
| ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--policy.mask_camera_keys`, `--policy.mask_patch_ratio`, `--policy.mask_patch_grid` | Training only: blanks a random `mask_patch_ratio` of the `mask_patch_grid` cells (default 6 × 8) of each listed camera, per sample, as MaskVLA ([arXiv 2609.23565](https://arxiv.org/abs/2609.23565)). |
| `--policy.mask_view_prob`                                                            | Training only: blanks each listed camera whole with this probability, per sample (view dropout, as M3, [arXiv 2608.22419](https://arxiv.org/abs/2608.22419)).                                          |
| `--policy.blank_camera_keys`                                                         | Training and inference: blanks these cameras on every frame. Set it in a trained policy's `config.json` to see how much it needs a camera.                                                             |
| `--policy.image_width`                                                               | Resizes every camera to this width before the ResNet. At 320, a 480 × 640 frame gives 80 tokens instead of 300.                                                                                        |

The masks act on the normalized frames: a blanked pixel is 0, the dataset's mean colour. Every other ACT option (`--policy.chunk_size`, `--policy.n_action_steps`, ...) works as for `--policy.type=act`.

```bash
uv run lerobot-train --config_path experiments/261116-act-occlusion-masking/train.yaml \
    --policy.mask_camera_keys '["observation.images.front","observation.images.top"]' --policy.mask_patch_ratio 0.1
```

Tests: `uv run pytest policies/lerobot_policy_act_mask/tests`.
