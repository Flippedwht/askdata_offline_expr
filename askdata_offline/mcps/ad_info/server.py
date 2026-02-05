#本地启动加载.env变量
import os
from dotenv import load_dotenv
mode = os.getenv("SWAGGER_VER","local")
if mode == "local":
    load_dotenv()
import json
import pandas as pd
import pandasai as pai
from fastmcp import FastMCP,Context
from typing import Annotated, AsyncGenerator
from pydantic import Field
# from ..utils.string import get_schema,get_file_description

# from ..utils.logger import logger
# from ..utils.http import SSEEvent





# Add instructions for how to interact with the server
mcp= FastMCP(
    name="Dataset_Info_Provider",
    instructions="""
        This server provides dataset info and dataset file tree info.
        Call get_dataset_info() to get dataset info dict.
        Call analyze_stream() to get streaming analysis results.
    """
)

from .tools import ds_qp

@mcp.tool(name="get_dataset_info")
async def get_dataset_info (
    sessionId: Annotated[str, Field(description="the chat session id")],
    dataset_id: Annotated[str, Field(description="the file id of the table file")],
    ctx: Context
    ):
    
    dataset_info = await ds_qp.scroll(
        config_key="dataset_info",
        limit=1,
        payload_filter={"metadata.dataSetId": dataset_id},
    )
    
    print("result:",dataset_info)
    return dataset_info


if __name__ == "__main__":
    mcp.run(
        transport="http",
        host="0.0.0.0",
        port=10090,
        path="/mcp/asdinfo",
        stateless_http=True,
        log_level="debug",
    )
