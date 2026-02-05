import asyncio
import json
from pathlib import Path
import traceback
from typing import Any, Callable, Optional, Sequence
import uuid
import aiosqlite

from pylib.langgraph_utils.checkpointer_utils import CheckpointerUtils

from ..llm.shared import format_user_provide_ds_info, format_user_provide_ds_info_w_kg

from pylib.langgraph_utils.langgraph_utils import LangGraphUtils

from pylib.langgraph_utils.llm_provider import LLMProvider


import pylib.az_jupyter_utils.tqdm as tqdm


class BatchedLangGraphDSGenerator:
    def __init__(
        self,
        sqlite_store_file: str,
        graph_precompiled,
        generation_per_ds: int | dict[str, int] = 1,
    ) -> None:

        self.__graph_precompiled = graph_precompiled

        self.__graph = None
        self.__sqlite_store_file = sqlite_store_file
        self.__conn = None

        self.target_ds_ids = []

        self.prepare_generation_target_dict(generation_per_ds=generation_per_ds)

    @property
    def conn(self) -> aiosqlite.Connection:
        assert isinstance(self.__conn, aiosqlite.Connection)
        return self.__conn

    @property
    def graph(self):
        return self.__graph

    async def commit(self):

        return await self.conn.commit()

    async def init(self):

        db_path = Path(self.__sqlite_store_file)

        # Create parent directory if needed (skip for in-memory/URI)
        is_uri = str(db_path).startswith("file:")
        if str(db_path) != ":memory:" and not is_uri:
            db_path.parent.mkdir(parents=True, exist_ok=True)
        # open connection (await!)
        self.__conn = await aiosqlite.connect(self.__sqlite_store_file)

        self.__graph = await self.connect_checkpointer(
            prec_graph=self.__graph_precompiled
        )
        async with self.conn.cursor() as cursor:

            # Optional pragmas
            await cursor.execute("PRAGMA journal_mode=WAL;")
            await cursor.execute("PRAGMA synchronous=NORMAL;")

            # Many datasets per session -> composite primary key
            await cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id  TEXT PRIMARY KEY,
                    status      INTEGER DEFAULT 0,
                    update_at DATETIME DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                """
            )

            await cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS wanted_dataset_ids (
                    dataset_id   TEXT PRIMARY KEY,
                    status      INTEGER DEFAULT 0,
                    update_at DATETIME DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                """
            )

            await cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS session_2_dataset_ids (
                    session_id  TEXT NOT NULL,
                    dataset_id  TEXT NOT NULL,
                    extra       TEXT DEFAULT '{{}}',
                    update_at DATETIME DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                    PRIMARY KEY (session_id,dataset_id)
                );
                """
            )

            await self.conn.commit()

        return True

    async def connect_checkpointer(self, prec_graph):
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        self.__checkpointer = AsyncSqliteSaver(self.conn)

        graph = prec_graph.compile(self.__checkpointer)
        return graph

    def prepare_generation_target_dict(
        self, generation_per_ds: int | dict[str, int] = 1
    ):
        if isinstance(generation_per_ds, dict) and all(
            isinstance(k, str) and isinstance(v, int) and v > 0
            for k, v in generation_per_ds.items()
        ):
            self.target_generation_count = generation_per_ds

            self.fallback_generation_count = 1
        elif isinstance(generation_per_ds, int) and generation_per_ds > 0:
            self.target_generation_count = {}
            self.fallback_generation_count = generation_per_ds
        else:
            raise ValueError(
                f"Unsupported value for generation per ds {generation_per_ds}"
            )

    async def set_generation_by_dataset_ids(self, dataset_ids: list[str]):

        async with self.conn.cursor() as cursor:
            await cursor.execute("DELETE FROM wanted_dataset_ids;")
            if dataset_ids:
                rows = [(did,) for did in dataset_ids]
                await cursor.executemany(
                    "INSERT OR IGNORE INTO wanted_dataset_ids (dataset_id) VALUES (?);",
                    rows,
                )
        await self.conn.commit()

        self.target_ds_ids = dataset_ids

    def get_dataset_ids(self) -> list[str]:

        if len(self.target_ds_ids) <= 0:

            from ..async_run import run_async_safely

            async def get_all_ds_ids():
                async with self.conn.cursor() as cursor:
                    await cursor.execute(
                        "SELECT dataset_id FROM wanted_dataset_ids ORDER BY dataset_id;"
                    )
                    rows = await cursor.fetchall()
                    return [row[0] for row in rows]

            self.target_ds_ids = run_async_safely(get_all_ds_ids())

            
        return self.target_ds_ids

    async def get_sessions_by_dataset_id(
        self,
        dataset_id: str,
        want_status: Optional[int] = None,
    ) -> list[str]:
        sql = """
        SELECT s.session_id
        FROM session_2_dataset_ids AS s2d
        JOIN sessions           AS s  ON s.session_id  = s2d.session_id
        WHERE s2d.dataset_id = ?
        {and_filter}
        ORDER BY s.session_id;
        """
        params: list = [dataset_id]
        and_filter = ""
        if want_status is not None:
            and_filter = "AND s.status = ?"
            params.append(want_status)

        sql = sql.format(and_filter=(" " + and_filter if and_filter else ""))
        async with self.conn.execute(sql, params) as cursor:
            rows = await cursor.fetchall()
            return [row[0] for row in rows]  # list of session_ids

    async def get_progress_by_dataset(
        self, want_status: int | None = 1
    ) -> dict[str, int]:
        sql = """
        SELECT
        w.dataset_id,
        COUNT(s2d.session_id) AS num_sessions
        FROM wanted_dataset_ids AS w
        LEFT JOIN session_2_dataset_ids AS s2d
            ON s2d.dataset_id = w.dataset_id
        LEFT JOIN sessions AS s
            ON s.session_id = s2d.session_id
            {and_filter}
        GROUP BY w.dataset_id
        ORDER BY w.dataset_id;
        """
        params: list = []
        and_filter = ""
        if want_status is not None:
            and_filter = "AND s.status = ?"
            params.append(want_status)

        # If no want_status, remove the dangling AND
        sql = sql.format(and_filter=(" " + and_filter if and_filter else ""))

        async with self.conn.execute(sql, params) as cursor:
            rows = await cursor.fetchall()
            return {row[0]: row[1] for row in rows}  # (dataset_id, num_sessions)

    async def get_progress_n(self):

        total_count = sum(
            self.get_ds_generation_target_count(dataset_id=dataset_id)
            for dataset_id in self.get_dataset_ids()
        )
        current_count = sum(
            i for i in (await self.get_progress_by_dataset(want_status=1)).values()
        )

        return current_count, total_count

    async def close(self) -> None:
        await self.conn.close()

    async def reset_all_session_status(self, status: int) -> int:
        sql = """
        UPDATE sessions
        SET status     = ?,
            update_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')
        """
        before = self.conn.total_changes
        await self.conn.execute(sql, (status,))
        await self.conn.commit()
        return self.conn.total_changes - before  # number of rows updated

    async def get_session_status(self, session_id: str) -> int | None:
        async with self.conn.execute(
            "SELECT  status FROM sessions WHERE session_id = ?;", (session_id,)
        ) as cur:
            rows = await cur.fetchall()

            rows = list(rows)

        if len(rows) == 1 and len(rows[0]) == 1:
            return rows[0][0]

        return None

    async def set_session_status(self, session_id: str, status: int) -> int:
        sql = """
        INSERT INTO sessions (session_id, status)
        VALUES (?, ?)
        ON CONFLICT(session_id) DO UPDATE
        SET status     = excluded.status,
            update_at = (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
        """
        before = self.conn.total_changes
        await self.conn.execute(sql, (session_id, status))
        await self.conn.commit()
        return self.conn.total_changes - before  # rows changed (0/1)

    async def get_all_linked_session_ids(self):
        async with self.conn.execute(
            "SELECT DISTINCT session_id FROM session_2_dataset_ids ORDER BY session_id;",
        ) as cur:
            rows = await cur.fetchall()
        return [r[0] for r in rows]
    
    async def set_session_lg_state(self,session_id:str,new_state:dict[str,Any]):
        assert self.graph

        return await self.graph.aupdate_state(
            {"configurable": {"thread_id": session_id}}, new_state
        )
    async def get_session_lg_state(self,session_id:str):
        assert self.graph

        return await LangGraphUtils.aget_session_state(graph=self.graph,session_id=session_id)
    async def delete_session_lg_state(self,session_id:str):
        assert self.graph

        return await LangGraphUtils.adelete_session_state(graph=self.graph,session_id=session_id)
    async def set_link_session_2_ds(self, session_id: str, dataset_id: str):
        sql = """
        INSERT INTO session_2_dataset_ids (session_id, dataset_id)
        VALUES (?, ?)
        ON CONFLICT(session_id, dataset_id) DO UPDATE
            SET update_at = (strftime('%Y-%m-%dT%H:%M:%fZ','now'));
        """
        before = self.conn.total_changes
        await self.conn.execute(sql, (session_id, dataset_id))
        await self.conn.commit()
        return self.conn.total_changes - before  # rows changed (0/1)

    async def get_dataset_id_from_session_id(
        self, session_id: str
    ) -> Optional[list[str]]:
        sql = "SELECT DISTINCT dataset_id FROM session_2_dataset_ids WHERE session_id = ?;"
        async with self.conn.execute(sql, (session_id,)) as cur:
            rows = await cur.fetchall()
        return [r[0] for r in rows] if rows else None

    async def generate_all_linked_session_ids(self):

        for ds_id in self.get_dataset_ids():
            # First we load all linked session ids
            currented_all_generated_count = await self.get_progress_by_dataset(
                want_status=None
            )
            want_gen_count = self.get_ds_generation_target_count(dataset_id=ds_id) - currented_all_generated_count.get(ds_id, 0)

            if want_gen_count < 0:
                continue

            for index in range(want_gen_count):
                gen_id = uuid.uuid4().hex

                await self.set_link_session_2_ds(session_id=gen_id, dataset_id=ds_id)

    def get_ds_generation_target_count(self, dataset_id: str):

        if dataset_id in self.get_dataset_ids():
            return self.target_generation_count.get(
                dataset_id, self.fallback_generation_count
            )
        else:
            return 0

    async def start_single_generation(
        self,
        session_id: str,
        prompt_dict: dict,
        llmp: LLMProvider,
        dataset_id: str,
        kick_off_template_key: str = "search_related_question.user",
        debug_level: int = 5,
        **kwargs,
    ):

        return await LangGraphUtils.quick_run_graph(
            self.graph,
            llmp=llmp,
            first_input=await format_user_provide_ds_info(
                dataset_id=dataset_id,
                template=prompt_dict[kick_off_template_key],
            ),
            session_id=session_id,
            prompt_dict=prompt_dict,
            debug_level=debug_level,
            inject_config_dict={"dataset_id": dataset_id},
        )

    async def start_simple_generation(
        self,
        prompt_dict: dict,
        llmp: LLMProvider,
        kick_off_template_key: str = "search_related_question.user",
        debug_level: int = 5,
        **kwargs,
    ):
        await self.generate_all_linked_session_ids()
        current_entry, total_entry = await self.get_progress_n()

        want_generated_ids = await self.get_all_linked_session_ids()

        current_token_used = 0

        with tqdm.tqdm(
            # initial=min(current_entry, total_entry),  # start offset
            total=len(want_generated_ids),
            bar_format="{bar} {l_bar} {n_fmt}/{total_fmt} - [spent: {elapsed}, left: {remaining}, speed: {rate_fmt}] {postfix}",
        ) as pbar:

            for gen_session_id in await self.get_all_linked_session_ids():

                if await self.get_session_status(gen_session_id) != 1:
                    try:
                        dataset_id = await self.get_dataset_id_from_session_id(
                            session_id=gen_session_id
                        )

                        assert (
                            dataset_id is not None
                            and isinstance(dataset_id, list)
                            and len(dataset_id) == 1
                        )

                        dataset_id = dataset_id[0]

                        if dataset_id  in self.target_ds_ids:
                            

                            await self.set_session_status(
                                session_id=gen_session_id, status=0
                            )
                            result = await self.start_single_generation(
                                session_id=gen_session_id,
                                prompt_dict=prompt_dict,
                                llmp=llmp,
                                dataset_id=dataset_id,
                                kick_off_template_key=kick_off_template_key,
                                debug_level=debug_level,
                                **kwargs,
                            )

                            current_token_used += (
                                LangGraphUtils.count_token_for_message_list(
                                    result.get("messages", [])
                                )[2]
                            )

                            await self.set_link_session_2_ds(
                                session_id=gen_session_id, dataset_id=dataset_id
                            )
                            await self.set_session_status(
                                session_id=gen_session_id, status=1
                            )
                            pbar.set_postfix_str(
                                f"tokens={current_token_used:,}"
                            )  # or set_postfix(tokens=current_token_used)
                        else:
                            print(f"Skipped generation for {dataset_id} due to not in mask.")
                    except Exception as ex:
                        traceback.print_exc()

                pbar.update(n=1)
        pbar.close()
        await self.conn.commit()

    async def start_concurrent_generation(
        self,
        prompt_dict: dict,
        llmp: LLMProvider,
        kick_off_template_key: str,
        debug_level: int = 5,
        max_concurrency: int = 4,  # ← control parallelism
        **kwargs,
    ):
        # ds_done = await self.get_progress_by_dataset(want_status=1)   # {dataset_id: count_done}
        # all_ds = self.get_dataset_ids()

        # # Build the work queue: one task per needed generation
        # work: list[str] = []
        # for ds in all_ds:
        #     need = max(0, self.get_ds_generation_target_count(dataset_id=ds) - ds_done.get(ds, 0))
        #     work.extend([ds] * need)

        # Nothing to do
        # if not work:
        #     return

        sem = asyncio.Semaphore(max_concurrency)
        pbar_lock = asyncio.Lock()
        tokens_lock = asyncio.Lock()
        current_tokens = 0

        want_generated_ids = await self.get_all_linked_session_ids()

        with tqdm.tqdm(
            total=len(want_generated_ids),
            initial=0,
            bar_format=(
                "{bar} {l_bar} {n_fmt}/{total_fmt} - "
                "[spent: {elapsed}, left: {remaining}, speed: {rate_fmt}] {postfix}"
            ),
        ) as pbar:

            async def one_generation(session_id: str):
                nonlocal current_tokens
                async with sem:
                    # TODO: Try fetch existing conversation and their status.
                    dataset_id = await self.get_dataset_id_from_session_id(
                        session_id=session_id
                    )
                    assert (
                        dataset_id is not None
                        and isinstance(dataset_id, list)
                        and len(dataset_id) == 1
                    )

                    dataset_id = dataset_id[0]

                    if dataset_id in self.target_ds_ids:
                        try:
                            # DB writes: ideally each method commits internally
                            await self.set_session_status(session_id=session_id, status=0)
                            # await self.set_link_session_2_ds(session_id=session_id, dataset_id=ds)

                            result = await self.start_single_generation(
                                session_id=session_id,
                                prompt_dict=prompt_dict,
                                llmp=llmp,
                                dataset_id=dataset_id,
                                kick_off_template_key=kick_off_template_key,
                                debug_level=debug_level,
                                **kwargs,
                            )

                            tokens = LangGraphUtils.count_token_for_message_list(
                                result.get("messages", [])
                            )[2]

                            # update shared counters with locks
                            async with tokens_lock:
                                current_tokens += tokens
                                tok = current_tokens

                            await self.set_session_status(session_id=session_id, status=1)



                        except Exception as ex:
                            print(ex)
                    else:
                        print(f"Skipped generation for {dataset_id} due to not in mask.")
                        # mark as failed; keep bar moving so it doesn't stall
                    async with pbar_lock:
                        pbar.set_postfix_str(f"error: {ex}")
                        pbar.update(1)


            # Kick off tasks
            tasks = [
                asyncio.create_task(one_generation(session_id))
                for session_id in want_generated_ids
            ]
            # Collect (don’t raise on first error)
            results = await asyncio.gather(*tasks, return_exceptions=True)

        # If your set_* methods don't commit internally, you can still do a final commit:
        await self.conn.commit()

        # Optional: surface errors
        errs = [r for r in results if isinstance(r, Exception)]
        if errs:
            print(f"{len(errs)} generation(s) errored; first: {errs[0]}")

    async def get_selected_sessions(self, session_ids: Sequence[str]):
        result = {}
        for session_id in session_ids:

            if True:
                state_snapshot = await LangGraphUtils.aget_session_state(
                    self.graph, session_id=session_id
                )
            else:
                state_snapshot = await CheckpointerUtils.aget_session_checkpoint(
                    session_id=session_id, checkpointer=self.__checkpointer
                )

            result[session_id] = state_snapshot
        return result

    async def list_sessions(self, status: int = 1) -> list[str]:
        async with self.conn.execute(
            "SELECT session_id, status FROM sessions WHERE status = ? ORDER BY session_id;",
            (status,),
        ) as cur:
            rows = await cur.fetchall()
        return [r[0] for r in rows]

    async def export_history_to_dict(
        self, entry_post_process_func: Callable[[dict], dict] | None = None
    ):
        try:
            sessions = await self.list_sessions()
            temp_dict = await self.get_selected_sessions(session_ids=sessions)

            if not isinstance(entry_post_process_func, Callable):
                entry_post_process_func = self.default_post_process_entry_function

            result = {
                k: LangGraphUtils.snapshot_to_dict(i) for k, i in temp_dict.items()
            }

            for k in result.keys():
                result[k]["dataset_id"] = await self.get_dataset_id_from_session_id(
                    session_id=k
                )
                if isinstance(result[k]["dataset_id"], list):
                    result[k]["dataset_id"] = result[k]["dataset_id"][0]

                result[k] = entry_post_process_func(result[k])

            return result

        except Exception as ex:
            traceback.print_exc()
        return None

    def default_post_process_entry_function(
        self, data_dict: dict[str, Any]
    ) -> dict[str, Any]:

        return data_dict

    async def export_to_json_file(
        self,
        json_file: str,
        entry_post_process_func: Callable[[dict], dict] | None = None,
    ):
        try:
            result = await self.export_history_to_dict(
                entry_post_process_func=entry_post_process_func
            )

            assert result is not None

            with open(json_file, mode="w") as writer:
                json.dump(result, writer, ensure_ascii=False, indent=2)

            return True

        except Exception as ex:
            traceback.print_exc()

        return False


class BatchedLangGraphDSGeneratorWKG(BatchedLangGraphDSGenerator):

    async def start_single_generation(
        self,
        session_id: str,
        prompt_dict: dict,
        llmp: LLMProvider,
        dataset_id: str,
        kick_off_template_key: str = "search_related_question.user",
        debug_level: int = 5,
        **kwargs,
    ):

        return await LangGraphUtils.quick_run_graph(
            self.graph,
            llmp=llmp,
            first_input=await format_user_provide_ds_info_w_kg(
                dataset_id=dataset_id,
                template=prompt_dict[kick_off_template_key],
            ),
            session_id=session_id,
            prompt_dict=prompt_dict,
            debug_level=debug_level,
            inject_config_dict={"dataset_id": dataset_id},
        )
