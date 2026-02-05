import asyncio
import json, copy
from pathlib import Path
import traceback
from typing import Any, Callable, Optional, Sequence
import uuid
import aiosqlite
from langchain_core.messages import (
    AnyMessage,
    BaseMessage,
    SystemMessage,
    AIMessage,
    HumanMessage,
    ToolMessage,
    trim_messages,
    merge_message_runs,
)
from pylib.langgraph_utils.prompt import PromptTemplateWrap

from pylib.langgraph_utils.checkpointer_utils import CheckpointerUtils

from ..llm.shared import format_user_provide_ds_info

from pylib.langgraph_utils.langgraph_utils import LangGraphUtils

from pylib.langgraph_utils.llm_provider import LLMProvider


from .batch_generation_controller import BatchedLangGraphDSGenerator

from .judge_result_parser import (
    AnswerResultProvider,
    SingleAskedQuestion,
    SingleJudgeResult,
)

from askdata_offline.llm.shared import format_user_judge_request, eval_data_payload_type


class BatchedLangGraphDSEvaluationGenerator(BatchedLangGraphDSGenerator):
    def __init__(
        self, sqlite_store_file: str, graph_precompiled, arp: AnswerResultProvider
    ) -> None:
        super().__init__(sqlite_store_file, graph_precompiled, generation_per_ds=1)

        self.arp = arp

    async def start_single_generation(
        self,
        session_id: str,
        prompt_dict: dict,
        llmp: LLMProvider,
        dataset_id: str,  #  This is mapped to asked question id
        kick_off_template_key: str = "judge_answers.user",
        debug_level: int = 2,
        add_reference_answer: bool = False,
        **kwargs,
    ):

        #We use question id here as dataset id
        request_qst = self.arp.data.get(dataset_id)

        assert isinstance(request_qst, SingleAskedQuestion), f"Invalid request qst object type."

        # payload=[
        #         {
        #             "question": request_qst.question,
        #             "answers": [request_qst.answers[key].answer_content for key in sorted(request_qst.answers.keys())],
        #             "reference_answer": request_qst.reference_answer if add_reference_answer else None
        #         }
        #     ]

        input_msg = HumanMessage(content=await format_user_judge_request(
                dataset_id=request_qst.src_dataset_id,
                template=prompt_dict[kick_off_template_key],
                payload=request_qst,
            ),
                additional_kwargs={
                    "content_key":dataset_id,
                    "raw_qst_content":request_qst.to_dict()
                }
                
            )

        return await LangGraphUtils.quick_run_graph(
            graph=self.graph,
            llmp=llmp,
            session_id=session_id,
            first_input=input_msg,
            prompt_dict=prompt_dict,
            debug_level=debug_level,
            inject_config_dict={
                "dataset_id": request_qst.src_dataset_id
            },
        )

    def quickly_judge_extract_tool_result(self,history_msg_list: list[dict]):
        for msg in history_msg_list:
            if (
                msg.get("type") == "tool"
                and msg.get("data", {}).get("name") == "post_judge_content"
            ):

                return msg.get("data", {}).get("artifact", {})

        return None

    def default_post_process_entry_function(
        self, data_dict: dict[str, Any]
    ) -> dict[str, Any]:

        dataset_id = data_dict["dataset_id"]

        ask_qst_entry = self.arp.data.get(dataset_id)

        if not isinstance(ask_qst_entry, SingleAskedQuestion):
            return {}

        ask_qst_entry = copy.deepcopy(ask_qst_entry)

        

        tool_result_data:dict[int,list[dict]] = self.quickly_judge_extract_tool_result(data_dict["messages"]) # type: ignore

        if isinstance(tool_result_data,dict) and "reviews" in tool_result_data:
            tool_result_data = {0:tool_result_data.get("reviews",[])} # type: ignore

        if not (isinstance(tool_result_data,dict) and 0 in tool_result_data and len(tool_result_data) == 1):
            print(f"Skipping mal formated data {dataset_id} in extract step 1.")
            return {}
        tool_result_data = tool_result_data[0] # type: ignore

        if not  (isinstance(tool_result_data,list) and all(isinstance(i,dict) for i in tool_result_data)):
            print(f"Skipping mal formated data {dataset_id} in extract step 2.")
            return {}

        want_eval_ans_keys = sorted(
            key
            for key, item in ask_qst_entry.answers.items()
            if item.evaluation is None and item.valid
        )

        for index, key in enumerate(sorted(want_eval_ans_keys)):

            if index >= len(tool_result_data):
                continue
            evaluation_res = SingleJudgeResult(
                index=f"{index}",
                score=tool_result_data[index].get("score"), # type: ignore
                reason=tool_result_data[index].get("reason"), # type: ignore
            )
            ask_qst_entry.answers[key].evaluation = evaluation_res

        return ask_qst_entry.to_dict()

    async def export_to_db_file(
        self,
        db_file: str,
        entry_post_process_func: Callable[[dict], dict] | None = None,
    ):
        try:
            result = await self.export_history_to_dict(
                entry_post_process_func=entry_post_process_func
            )

            assert result is not None

            async with aiosqlite.connect(database=db_file) as db:

                enforce_foreign_key = "PRAGMA foreign_keys = ON;"

                create_table_qst = """
                CREATE TABLE IF NOT EXISTS question_info (
                    qst_id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    lg_session_id TEXT,
                    choices TEXT,
                    origin_answer TEXT,
                    dataset_id TEXT,
                    status INT CHECK(status >= 0)
                );
                """

                create_table_ans = """
                CREATE TABLE IF NOT EXISTS ans_info (
                    qst_id TEXT,
                    source TEXT NOT NULL,
                    ans_content TEXT,
                    extra_data TEXT,
                    eval_index TEXT,
                    eval_score FLOAT,
                    eval_reason TEXT,
                    status INT CHECK(status >= 0),
                    PRIMARY KEY (qst_id, source),
                    FOREIGN KEY (qst_id) REFERENCES question_info(qst_id)
                        ON DELETE CASCADE
                        ON UPDATE CASCADE
                );
                """

                create_score_index = """
                    CREATE INDEX IF NOT EXISTS ans_info_score_idx ON ans_info(eval_score);
                """

                create_source_index = """
                    CREATE INDEX IF NOT EXISTS ans_info_source_idx
                        ON ans_info(source);
                """

                await db.execute(enforce_foreign_key)
                await db.execute(create_table_qst)
                await db.execute(create_table_ans)
                await db.execute(create_score_index)
                await db.execute(create_source_index)

                insert_qst_sql = """
                INSERT INTO question_info (
                    qst_id,
                    question,
                    lg_session_id,
                    choices,
                    origin_answer,
                    dataset_id,
                    status
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT(qst_id) DO UPDATE SET
                    question      = COALESCE(excluded.question,      question_info.question),
                    lg_session_id = COALESCE(excluded.lg_session_id, question_info.lg_session_id),
                    choices       = COALESCE(excluded.choices,       question_info.choices),
                    origin_answer = COALESCE(excluded.origin_answer, question_info.origin_answer),
                    dataset_id    = COALESCE(excluded.dataset_id,    question_info.dataset_id),
                    status        = COALESCE(excluded.status,        question_info.status);

                """

                insert_ans_sql = """
                INSERT INTO ans_info (
                    qst_id,
                    source,
                    ans_content,
                    extra_data,
                    eval_index,
                    eval_score,
                    eval_reason,
                    status
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT(qst_id, source) DO UPDATE SET
                    ans_content = COALESCE(excluded.ans_content, ans_info.ans_content),
                    extra_data  = COALESCE(excluded.extra_data,  ans_info.extra_data),
                    eval_index  = COALESCE(excluded.eval_index,  ans_info.eval_index),
                    eval_score  = COALESCE(excluded.eval_score,  ans_info.eval_score),
                    eval_reason = COALESCE(excluded.eval_reason, ans_info.eval_reason),
                    status      = COALESCE(excluded.status,      ans_info.status);

                """

                cursor = await db.cursor()

                # for qst_key,qst in self.arp.get_evaluate_qsts():
                #     if not qst:
                #         continue



                for session_id, qst in result.items():
                    if not qst:
                        continue

                    await cursor.execute(
                        insert_qst_sql,
                        (
                            qst["index"],
                            qst["question"],
                            None,
                            (
                                json.dumps(qst.get("choices"), ensure_ascii=False)
                                if qst.get("choices")
                                else None
                            ),
                            qst["reference_answer"],
                            qst["src_dataset_id"],
                            0,
                        ),
                    )

                    await cursor.execute(
                        insert_qst_sql,
                        (
                            qst["index"],
                            qst["question"],
                            session_id,
                            (
                                json.dumps(qst.get("choices"), ensure_ascii=False)
                                if qst.get("choices")
                                else None
                            ),
                            qst["reference_answer"],
                            qst["src_dataset_id"],
                            1,
                        ),
                    )

                    for source_id, ans_data in qst.get("answers", {}).items():

                        eval_data = ans_data.get("evaluation")
                        if not eval_data:
                            eval_data = {}
                        await cursor.execute(
                            insert_ans_sql,
                            (
                                qst["index"],
                                source_id,
                                ans_data["answer_content"],
                                (
                                    json.dumps(ans_data.get("extra_data"), ensure_ascii=False)
                                    if ans_data.get("extra_data")
                                    else None
                                ),
                                eval_data.get("index"),
                                eval_data.get("score"),
                                eval_data.get("reason"),
                                1 if ans_data.get("valid") else 0,
                            ),
                        )



                await db.commit()
            return True

        except Exception as ex:
            traceback.print_exc()

        return False
