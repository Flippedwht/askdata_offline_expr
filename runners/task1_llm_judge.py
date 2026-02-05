from .shared import *

from askdata_offline.async_run import run_async_safely




if __name__ == "__main__":
    run_async_safely(
        wrapped_judge_runner(
            tag="task1",
            judge_src_dir="data/judge_srcs/baseline_tasks_v2_4_llm/task1",
            judge_store_dir="data/langgraph/judge_task1_llm_v4_normal",
            hall_rate_mode=False,
        )
    )

    run_async_safely(
        wrapped_judge_runner(
            tag="task1",
            judge_src_dir="data/judge_srcs/baseline_tasks_v2_4_llm/task1",
            judge_store_dir="data/langgraph/judge_task1_llm_v4_hallu",
            hall_rate_mode=True,
        )
    )
