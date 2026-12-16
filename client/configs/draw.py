"""Drawing client preset."""

_base_ = ["sort.py"]

inference_cfg = dict(debug_tasks=["Draw the pattern."])
eval_cfg = dict(
    output_dir="../work_dirs/client/evaluation/draw",
    checkpoints=[dict(name="iclduo_draw", config="deploy.py", host="127.0.0.1", port=9000)],
    tasks=[dict(prompt_en="Draw the pattern.", prompt_zh="绘制图案",
                milestones=(("complete", "Complete the drawing"),))],
)
