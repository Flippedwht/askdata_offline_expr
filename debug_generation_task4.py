from dotenv import load_dotenv
import os
from pathlib import Path
from pprint import pprint

# load variables from .env into environment
load_dotenv()

from askdata_offline.async_run import run_async_safely

from askdata_offline.llm.graphs.ask_qst_v1 import (
    generate_graph as generate_graph_askqst_v1,
)
from askdata_offline.llm.graphs.ask_qst_v1.prompt import (
    prompt_dict_test0 as asksqst_v1_prompts,
)
from pylib.langgraph_utils.prompt import PromptTemplateWrap
from askdata_offline.llm.shared import CheckpointerUtils, LangGraphUtils

from askdata_offline.classes.batch_generation_controller import (
    BatchedLangGraphDSGenerator,
)
from askdata_offline.classes.dataset_info_provider import DatasetFileInfoProvider
from pylib.langgraph_utils.llm_provider import LLMProvider

dsfip = DatasetFileInfoProvider(root_dir=Path("data/data_files"))

all_dataset_ids = dsfip.get_all_dataset_ids()

from askdata_offline.llm.tools.graph_tools import graph_store
from askdata_offline.llm.graphs.ask_kg_v0 import (
    generate_graph as generate_graph_ask_kg_v0,
)
from askdata_offline.llm.graphs.ask_kg_v0.prompt import (
    prompt_dict0 as ask_kg_v0_prompt_dict_v0,
)
from askdata_offline.classes.batch_generation_controller import (
    BatchedLangGraphDSGeneratorWKG,
)

has_graph_ds_ids = set([key[len("aigg-") :] for key in graph_store.list_graphs()])


async def main():
    base_work_dir = "data/langgraph/test_generate_task4_v2"

    test_db_file = f"{base_work_dir}/test-batch.db"

    bg = BatchedLangGraphDSGeneratorWKG(
        sqlite_store_file=test_db_file,
        graph_precompiled=await generate_graph_ask_kg_v0(),
        generation_per_ds=1,
    )

    await bg.init()
    await bg.set_generation_by_dataset_ids(dataset_ids=has_graph_ds_ids)
    await bg.get_progress_n()

    from askdata_offline.llm.shared import llmp

    await bg.start_concurrent_generation(
        prompt_dict=ask_kg_v0_prompt_dict_v0,
        llmp=llmp,
        kick_off_template_key="search_related_question.user",
        debug_level=1,
    )

    await bg.export_to_json_file(json_file=f"{base_work_dir}/output.json")


if __name__ == "__main__":
    run_async_safely(main())
    