# Docker

`Dockerfile.user` builds a container image with this repository, the pinned upstream LeRobot and every extra
(`uv sync --locked --extra all`), plus the NexArm plugins from the default dependency
group. The research policies (`--extra dem`, `--extra bspline`) are not in the image. It works on CPU out of the box (`MUJOCO_GL=osmesa`), and includes the locked Linux PyTorch CUDA wheels
so GPU hosts can run with `--gpus all -e MUJOCO_GL=egl`; the non-root user is added to `dialout` and `video`
for `/dev/` USB/camera access.

```bash
make build-user                    # docker build -f docker/Dockerfile.user -t lerobot-user .
docker run -it --rm lerobot-user
```

Run it from the repository root with the Git LFS files pulled (`git lfs pull`); the build copies the
checkout. GPU, ROCm, Jetson and benchmark images are maintained upstream in
[huggingface/lerobot](https://github.com/huggingface/lerobot/tree/main/docker).
