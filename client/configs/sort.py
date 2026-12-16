"""Sort-item client preset; retain the existing EVA evaluation protocol."""

_base_ = ["deploy.py", "evaluation.py"]

eval_cfg = dict(
    output_dir="../work_dirs/client/evaluation/sort",
    trials_per_prompt=13,
    storage=dict(fps=15),
    cli_mode="real",
    inference_strategy="sync",
    checkpoints=[dict(name="iclduo_sort", config="deploy.py", host="127.0.0.1", port=8000)],
    tasks=[dict(prompt_en="Sort the items.", prompt_zh="整理物品",
                milestones=(("complete", "Sort all items correctly"),))],
)
