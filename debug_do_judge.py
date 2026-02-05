from dotenv import load_dotenv
import os
from pathlib import Path
from pprint import pprint

# load variables from .env into environment
load_dotenv()


from askdata_offline.classes.judge_result_parser import AnswerResultProvider, Path
from askdata_offline.llm.shared import llmp

from pylib.langgraph_utils.prompt import PromptTemplateWrap
from askdata_offline.llm.shared import CheckpointerUtils, LangGraphUtils
from askdata_offline.llm.graphs.judger_v0 import (
    generate_graph as generate_juedge_v0_graph,
)
from askdata_offline.llm.graphs.judger_v0.prompt import (
    default_prompt as judger_prompt_dict0,
)

from askdata_offline.classes.batch_generation_controller import (
    BatchedLangGraphDSGenerator,
)
from askdata_offline.classes.dataset_info_provider import DatasetFileInfoProvider
from askdata_offline.classes.batch_judge_generation import (
    BatchedLangGraphDSEvaluationGenerator,
)


async def quick_batch_juedge(arp, base_work_dir: str):

    bg = BatchedLangGraphDSEvaluationGenerator(
        sqlite_store_file=f"{base_work_dir}/langgraph.db",
        arp=arp,
        graph_precompiled=await generate_juedge_v0_graph(),
    )

    await bg.init()
    await bg.set_generation_by_dataset_ids(dataset_ids=list(arp.data.keys()))
    await bg.get_progress_n()

    await bg.start_concurrent_generation(
        prompt_dict=judger_prompt_dict0,
        llmp=llmp,
        kick_off_template_key="judge_answers.user",
        add_reference_answer=True,
    )

    await bg.export_to_json_file(json_file=f"{base_work_dir}/output.json")
    return True

async def run_task():
    await quick_batch_juedge(
        arp=AnswerResultProvider(result_dir="data/judge_srcs/baseline_tasks/task1"),
        base_work_dir="data/langgraph/judge_20251009/task1",
    )
    print("Task 1 completed")
    await quick_batch_juedge(
        arp=AnswerResultProvider(result_dir="data/judge_srcs/baseline_tasks/task2"),
        base_work_dir="data/langgraph/judge_20251009/task2",
    )
    print("Task 2 completed")
    await quick_batch_juedge(
        arp=AnswerResultProvider(result_dir="data/judge_srcs/baseline_tasks/task3"),
        base_work_dir="data/langgraph/judge_20251009/task3",
    )
    print("Task 3 completed")


from askdata_offline.async_run import run_async_safely

run_async_safely(run_task())

