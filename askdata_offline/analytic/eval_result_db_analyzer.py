import os
from pathlib import Path
from typing import Callable, Sequence
import aiosqlite
import pandas as pd


def default_metric_file_extract(file_name:str):

    suffix_content = "_result.db"
    if len(file_name) <= len(suffix_content):
        return None
    if not file_name.endswith(suffix_content):
        return None


    return file_name[:-len(suffix_content)]


class MultiEvalResultDBAnalyzer:
    def __init__(self, store_folder:str|Path, metric_name_extractor:Callable[[str],str|None]=  default_metric_file_extract) -> None:
        
        if isinstance(store_folder,str):
            store_folder = Path(store_folder)
        self.store_folder = store_folder

        self.metric_name_extractor = metric_name_extractor

        self._result = None

    async def load(self):
        """
        Asynchronously load all result DBs from the folder
        and collect their metric DataFrames.
        """
        all_results = {}

        for file_path in self.store_folder.glob("*.db"):
            metric_name = self.metric_name_extractor(file_path.name)
            if metric_name is None:
                continue

            erdba = EvalResultDBAnalyzer(
                db_file=str(file_path),
                read_only=True,
            )
            await erdba.init()
            df = await erdba.get_source_metric_df()
            # rename relevant columns
            # Automatically rename every column except join keys
            rename_map = {
                col: f"{metric_name}_{col}"
                for col in df.columns
                if col not in ("source",)
            }
            df = df.rename(columns=rename_map)

            all_results[metric_name] = df


        self._result = all_results

    def get_merged_df(self, post_process_fn:Callable[[pd.DataFrame],pd.DataFrame]|None=None)->pd.DataFrame|None:
        assert self._result

        merged_df = None
        name_map = {}

        for name, df in self._result.items():
            name_map[name] = list(df.columns)

            if merged_df is None:
                merged_df = df
            else:
                merged_df = merged_df.join(df, how="outer")

        #merged_df.set_index(keys="source", inplace=True)
        # Apply optional post-processing function
        if callable(post_process_fn):
            merged_df = post_process_fn(merged_df)

        return merged_df

    


class EvalResultDBAnalyzer:
    def __init__(self, db_file: str, read_only: bool = False,qst_id_select_mask:Sequence[str] | None = None) -> None:
        """
        :param db_file: Path to the SQLite database file.
        :param read_only: If True, opens the database in read-only mode.
        """
        self.__db_file_path = db_file
        self.__read_only = read_only
        self.__con: aiosqlite.Connection | None = None

        self.qst_id_select_mask = qst_id_select_mask

    @property
    def filter_id_condition(self):

        if self.qst_id_select_mask is None or len(self.qst_id_select_mask) == 0:
            return "1 = 1"
        else:

            return ","

    async def init(self):
        """Initialize the async SQLite connection, with optional read-only mode."""
        if self.__con is not None:
            return self  # Already initialized

        # Ensure file exists before opening in read-only mode
        if self.__read_only and not os.path.exists(self.__db_file_path):
            raise FileNotFoundError(f"Database file not found: {self.__db_file_path}")

        # Build connection string
        if self.__read_only:
            # SQLite URI syntax for read-only mode
            db_uri = f"file:{os.path.abspath(self.__db_file_path)}?mode=ro"
            self.__con = await aiosqlite.connect(db_uri, uri=True)
        else:
            self.__con = await aiosqlite.connect(self.__db_file_path)

        # Enforce foreign keys (safe even in read-only mode)
        await self.__con.execute("PRAGMA foreign_keys = ON;")

        # WAL mode for concurrent reads (only if writable)
        if not self.__read_only:
            await self.__con.execute("PRAGMA journal_mode = WAL;")

        # Dict-like row access
        #self.__con.row_factory = aiosqlite.Row

        return self
    
    @property
    def connected(self):
        return isinstance(self.__con,aiosqlite.Connection)
    
    async def execute_simple_scalar_query(self,
        query: str,
        params: tuple = (),
        use_cursor: None | aiosqlite.Cursor = None,
    ):
        assert self.connected
        # Use an existing cursor if provided, otherwise open a temporary one
        if use_cursor is not None:
            await use_cursor.execute(query, params)
            row = await use_cursor.fetchone()
        else:
            async with self.__con.execute(query, params) as cursor: # type: ignore
                row = await cursor.fetchone()

        return row[0] if row else None

    async def execute_simple_vector_query(
        self,
        query: str,
        params: tuple = (),
        use_cursor: None | aiosqlite.Cursor = None,
    ):
        """
        Execute a query expected to return a single-column result (a vector).
        Returns a list of values from the first column of all rows.
        Example:
            SELECT id FROM question_info WHERE status > 0;
        """
        assert self.connected

        if use_cursor is not None:
            await use_cursor.execute(query, params)
            rows = await use_cursor.fetchall()
        else:
            async with self.__con.execute(query, params) as cursor: # type: ignore
                rows = await cursor.fetchall()

        # Return only the first column of each row
        return [r[0] for r in rows] if rows else []

    async def execute_dataframe_query(
        self,
        query: str,
        params: tuple = (),
    ) -> pd.DataFrame:
        """
        Execute a query and return the result as a pandas DataFrame.
        """
        assert self.connected

        async with self.__con.execute(query, params) as cursor: # type: ignore
            rows = await cursor.fetchall()
            col_names = [desc[0] for desc in cursor.description]  # column names

        # Build DataFrame
        df = pd.DataFrame(rows, columns=col_names)
        return df

    async def get_overall_metrics(self):
        """
        Retrieve total and valid counts of questions from the database.
        """
        assert self.connected

        # Option 1 — use a temporary cursor each time (simpler)
        total_qst_count = await self.execute_simple_scalar_query(
            "SELECT COUNT(*) FROM question_info;"
        )

        valid_qst_count = await self.execute_simple_scalar_query(
            "SELECT COUNT(*) FROM question_info WHERE status > 0;"
        )



        return {
            "count": total_qst_count or 0,
            "valid_count": valid_qst_count or 0,
        }

    async def get_ans_groups(self):
        return await self.execute_simple_vector_query(query="SELECT DISTINCT source FROM ans_info")
    

    async def get_source_metric_df(self):


        query_str = """
        SELECT 
            source,
            COUNT(*) AS total_count,
            SUM(CASE WHEN status = 0 THEN 1 ELSE 0 END) AS failed_count,
            SUM(CASE WHEN status > 0 THEN 1 ELSE 0 END) AS valid_count,
            (
                CAST(SUM(CASE WHEN status > 0 THEN 1 ELSE 0 END) AS FLOAT)
                / NULLIF(COUNT(*), 0) * 100.0
            ) AS success_rate,
            AVG(eval_score) AS avg_score,
            MAX(eval_score) AS max_score,
            MIN(eval_score) AS min_score,
            SQRT(AVG(eval_score * eval_score) - AVG(eval_score) * AVG(eval_score)) AS std_score
        FROM ans_info
        GROUP BY source;

        """

        result = await self.execute_dataframe_query(query=query_str)

        

        return result.set_index(keys="source")
    