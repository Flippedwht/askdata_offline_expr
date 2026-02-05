from dotenv import load_dotenv
import os
from pathlib import Path
from pprint import pprint

from pylib.az_jupyter_utils.tqdm import trange, tqdm

# load variables from .env into environment
load_dotenv()


import json
from pathlib import Path
from askdata_offline.analytic.eval_result_db_analyzer import (
    EvalResultDBAnalyzer,
    MultiEvalResultDBAnalyzer,
)


def quick_get_json_file(file_path: Path | str):
    if isinstance(file_path, str):
        file_path = Path(file_path)

    with file_path.open(mode="r") as file:

        return json.load(file)


def quick_dump_json_file(object_data: dict | list, file_path: Path | str):
    if isinstance(file_path, str):
        file_path = Path(file_path)

    with file_path.open(mode="w") as file:
        json.dump(object_data, file, ensure_ascii=False, indent=4)

    return True

from askdata_offline.llm.tools.graph_tools import graph_store, AzGraphDictionaryStore
from askdata_offline.llm.shared import dsfip
from az_py_toolset.visualization.pyvis import PyVisVisualizerUtils
from typing import Callable

import pandas as pd
from askdata_offline.analytic.eval_result_db_analyzer import MultiEvalResultDBAnalyzer
from askdata_offline.classes.judge_result_parser import AnswerResultProvider, Path
from askdata_offline.llm.shared import llmp

from pylib.langgraph_utils.prompt import PromptTemplateWrap
from askdata_offline.llm.shared import CheckpointerUtils, LangGraphUtils
from askdata_offline.llm.graphs.judger_v0 import (
    generate_graph as generate_juedge_v0_graph,
)
from askdata_offline.llm.graphs.judger_v0.prompt import (
    judge_accuracy_dict,
    judge_reference_dict,
)

from askdata_offline.classes.batch_generation_controller import (
    BatchedLangGraphDSGenerator,
)
from askdata_offline.classes.dataset_info_provider import DatasetFileInfoProvider
from askdata_offline.classes.batch_judge_generation import (
    BatchedLangGraphDSEvaluationGenerator,
)

import json


async def quick_get_judge_batcher(
    arp, base_work_dir: str, store_name: str = "langgraph.db"
):
    bg = BatchedLangGraphDSEvaluationGenerator(
        sqlite_store_file=f"{base_work_dir}/{store_name}",
        arp=arp,
        graph_precompiled=await generate_juedge_v0_graph(),
    )

    await bg.init()
    await bg.set_generation_by_dataset_ids(
        dataset_ids=list(arp.get_qst_selection_mask())
    )
    return bg


async def quick_batch_judge(arp, base_work_dir: str, judge_prompt_dict: dict):
    bg = await quick_get_judge_batcher(
        arp=arp,
        base_work_dir=base_work_dir,
    )

    print("current progress", await bg.get_progress_n())

    await bg.start_concurrent_generation(
        prompt_dict=judge_prompt_dict,
        llmp=llmp,
        kick_off_template_key="judge_answers.user",
        add_reference_answer=True,
        debug_level=1,
    )

    await bg.export_to_json_file(json_file=f"{base_work_dir}/output.json")
    await bg.export_to_db_file(db_file=f"{base_work_dir}/result.db")
    return True


async def quick_batch_judge_v2(arp, base_work_dir: str):
    bg = await quick_get_judge_batcher(
        arp=arp, base_work_dir=base_work_dir, store_name="lg_conv_accuracy.db"
    )

    print("current progress", await bg.get_progress_n())

    await bg.start_concurrent_generation(
        prompt_dict=judge_accuracy_dict,
        llmp=llmp,
        kick_off_template_key="judge_answers.user",
        add_reference_answer=True,
        debug_level=1,
    )

    await bg.export_to_json_file(json_file=f"{base_work_dir}/accuracy_output.json")
    await bg.export_to_db_file(db_file=f"{base_work_dir}/accuracy_result.db")

    bg2 = await quick_get_judge_batcher(
        arp=arp, base_work_dir=base_work_dir, store_name="lg_conv_reference_truth.db"
    )

    print("current progress", await bg2.get_progress_n())

    await bg2.start_concurrent_generation(
        prompt_dict=judge_reference_dict,
        llmp=llmp,
        kick_off_template_key="judge_answers.user",
        add_reference_answer=True,
        debug_level=1,
    )

    await bg2.export_to_json_file(
        json_file=f"{base_work_dir}/reference_truth_output.json"
    )
    await bg2.export_to_db_file(db_file=f"{base_work_dir}/reference_truth_result.db")

    return True


def add_hall_rate_for_df(df: pd.DataFrame):
    df["hallu_rate"] = 100 - df["accuracy_avg_score"]
    return df



async def wrapped_judge_runner(
    tag: str, judge_src_dir: str, judge_store_dir: str, hall_rate_mode: bool = False
):

    arp = AnswerResultProvider(result_dir=judge_src_dir)

    task_eval_ids = quick_get_json_file(
        f"data/judge_srcs/task_selection/{tag}_{'normal' if not hall_rate_mode else 'hallu'}_selection_list.json"
    )

    arp.set_qst_selection_mask(task_eval_ids)

    print(f"{tag} ARP question count {len(list(arp.get_evaluate_qsts()))})")

    
    await quick_batch_judge_v2(
        arp=arp,
        base_work_dir=judge_store_dir,
    )


    meval = MultiEvalResultDBAnalyzer(
        store_folder=judge_store_dir
    )

    await meval.load()
    merged_df:pd.DataFrame = meval.get_merged_df(
        post_process_fn=add_hall_rate_for_df if hall_rate_mode else None
    ) # type: ignore

    merged_df.to_csv(
        os.path.join(judge_store_dir, f"{tag}_{'normal' if not hall_rate_mode else 'hallu'}_final_metrics.csv"),
        index=True,  # ✅ keeps the index
    )

    return True
