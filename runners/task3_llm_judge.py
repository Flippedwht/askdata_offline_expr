from .shared import *

from askdata_offline.async_run import run_async_safely




if __name__ == "__main__":
    run_tag = "task3"
    run_async_safely(
        wrapped_judge_runner(
            tag=run_tag,
            judge_src_dir=f"data/judge_srcs/baseline_tasks_v2_4_llm/{run_tag}",
            judge_store_dir=f"data/langgraph/judge_{run_tag}_llm_v4_normal",
            hall_rate_mode=False,
        )
    )

    run_async_safely(
        wrapped_judge_runner(
            tag=run_tag,
            judge_src_dir=f"data/judge_srcs/baseline_tasks_v2_4_llm/{run_tag}",
            judge_store_dir=f"data/langgraph/judge_{run_tag}_llm_v4_hallu",
            hall_rate_mode=True,
        )
    )
