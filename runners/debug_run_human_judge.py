import random
from dotenv import load_dotenv
import os
from pathlib import Path
from pprint import pprint
import json


# load variables from .env into environment
load_dotenv()

from askdata_offline.analytic.human_eval_helper import HumanEvaluationHelper
from askdata_offline.async_run import run_async_safely
from askdata_offline.classes.judge_result_parser import AnswerResultProvider
from pylib.az_jupyter_utils.tqdm import trange, tqdm
from askdata_offline.llm.shared import dsfip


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


task1_human_id_file = "data/judge_srcs/task_selection/task1_human_selection_list.json"
task1_normal_id_file = "data/judge_srcs/task_selection/task1_normal_selection_list.json"

task2_human_id_file = "data/judge_srcs/task_selection/task2_human_selection_list.json"
task2_normal_id_file = "data/judge_srcs/task_selection/task2_normal_selection_list.json"

task3_human_id_file = "data/judge_srcs/task_selection/task3_human_selection_list.json"
task3_normal_id_file = "data/judge_srcs/task_selection/task3_normal_selection_list.json"

SAMPLE_COUNT = 5


def get_sampled_qst_ids(human_id_file):
    if os.path.isfile(human_id_file):
        return quick_get_json_file(human_id_file)
    else:

        raise FileNotFoundError(f"Cannot find valid file id file for {human_id_file}.")
        # task_normal_selected_ids = quick_get_json_file(total_id_file)
        # random.seed(8965)

        # task_human_selected_ids = random.sample(task_normal_selected_ids, SAMPLE_COUNT)
        # quick_dump_json_file(task_human_selected_ids, human_id_file)

    return task_human_selected_ids


def get_human_selected_ids(task_id: int):
    if task_id == 1:
        task1_human_selected_ids = get_sampled_qst_ids(
            task1_human_id_file
        )
        return task1_human_selected_ids
    elif task_id == 2:
        task2_human_selected_ids = get_sampled_qst_ids(
            task2_human_id_file
        )
        return task2_human_selected_ids
    elif task_id == 3:
        task3_human_selected_ids = get_sampled_qst_ids(
            task3_human_id_file
        )
        return task3_human_selected_ids

    raise ValueError(f"Unknown task partition {task_id}")


def get_ds_tree_info(ds_id: str):
    result = str(dsfip.get_dataset_metadata(ds_id))

    result += str(
        run_async_safely(dsfip.get_dataset_root_node(ds_id).generate_slim_dict())
    )

    return result


def main(run_task: int = 1):
    if run_task >= 1 and run_task <= 4:
        arp = AnswerResultProvider(
            result_dir=f"data/judge_srcs/task_comparison_full/task{run_task}"
        )

        task_human_selected_ids = get_human_selected_ids(run_task)

        arp.set_qst_selection_mask(selected_qst_ids=task_human_selected_ids)

        task_chp_file = f"data/judge_srcs/human_chp/task{run_task}_human_rate.json"

        if os.path.exists(task_chp_file):
            data_payload = quick_get_json_file(task_chp_file)
            heh = HumanEvaluationHelper.from_dict(data=data_payload, arp=arp)
        else:
            heh = HumanEvaluationHelper(
                arp=arp,
                sampled_qst_ids=task_human_selected_ids,
                save_file_path=task_chp_file,
            )
        heh.interaction_input(gather_ds_info=get_ds_tree_info)
    else:
        raise Exception(f"Unknown configured task {run_task}.")


import argparse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Human eval runner")
    parser.add_argument("task", help="Select run task n")  # first positional arg
    args = parser.parse_args()
    main(int(args.task))
