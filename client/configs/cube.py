"""Cube-alignment client preset."""

_base_ = ["sort.py"]

inference_cfg = dict(debug_tasks=["Align the cube."])
eval_cfg = dict(
    output_dir="../work_dirs/client/evaluation/cube",
    checkpoints=[dict(name="iclduo_cube", config="deploy.py", host="127.0.0.1", port=8000)],
    tasks=[dict(prompt_en="Align the cube.", prompt_zh="对齐方块",
                milestones=(("complete", "Align the cube correctly"),))],
)
