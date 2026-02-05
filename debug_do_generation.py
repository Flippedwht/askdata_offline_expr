from dotenv import load_dotenv
import os
from pathlib import Path
from pprint import pprint

# load variables from .env into environment
load_dotenv()


from pathlib import Path
from askdata_offline.llm.shared import (
    format_user_judge_request,
    format_user_provide_ds_info,
    eval_data_payload_type,
    llmp,
)
from askdata_offline.llm.tools.graph_tools import graph_store

from pylib.langgraph_utils.prompt import PromptTemplateWrap
from askdata_offline.llm.shared import CheckpointerUtils, LangGraphUtils

from askdata_offline.classes.batch_generation_controller import (
    BatchedLangGraphDSGenerator,
)
from askdata_offline.classes.dataset_info_provider import DatasetFileInfoProvider
from pylib.langgraph_utils.llm_provider import LLMProvider

dsfip = DatasetFileInfoProvider(root_dir=Path("data/data_files"))

all_dataset_ids = dsfip.get_all_dataset_ids()
from askdata_offline.llm.graphs.build_kg_v1 import generate_graph
from askdata_offline.llm.graphs.build_kg_v1.prompt import prompt_dict0


async def run_task():
    base_work_dir = "data/langgraph/test_batch_bkg1"

    test_db_file = f"{base_work_dir}/test-batch.db"

    bg = BatchedLangGraphDSGenerator(
        sqlite_store_file=test_db_file,
        graph_precompiled=await generate_graph(),
        generation_per_ds=1,
    )

    await bg.init()
    await bg.set_generation_by_dataset_ids(dataset_ids=all_dataset_ids)
    await bg.get_progress_n()

    await bg.start_concurrent_generation(
        prompt_dict=prompt_dict0,
        llmp=llmp,
        kick_off_template_key="llm_select_files.user",
        debug_level=1,
    )

from askdata_offline.async_run import run_async_safely


run_async_safely(run_task())

