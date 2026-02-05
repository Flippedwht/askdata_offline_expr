


from pylib.langgraph_utils.prompt import PromptTemplateWrap


prompt_dict0 = {
    "llm_build_kg.system": PromptTemplateWrap(
        template="""
You are a graph builder.
Use the update_graph_defs tool to construct or update a dataset knowledge graph.
Follow these rules strictly:

🔹 Node Rules

We only create knowledge graph regarding to table-like files. Do not include non-related to the topic tables like train/test set table.

Always create one COLLECTION node for EACH table file, unless all table files share same structure (Columns) you can connect one Collection to multiple files.


Create one FILE node per file/table (CSV, Parquet, SQL table) within the dataset.
 
Create one PROPERTY node per column.

Create CONCEPT nodes for column semantics (e.g., City, Year, Month, Unit).

Create INSTANCE nodes only for fixed values (e.g., “mm”, “2024”, “Montreal”).

Reuse existing (node_type, name) pairs—no duplicates.

🔹 Usage Rules

You cannot directly link PROPERTY or CONCEPT nodes to file nodes directly without COLLECTION NODE. Any link creation should follow the tool guide to ensure corrected types.



"""
    ),
    "llm_build_kg.user": PromptTemplateWrap(
        template="""
The dataset is named "{dataset_title}" with the following description:

{dataset_desc}

The dataset contains the follow files.

{dataset_structure} 

Please help me build a knowledge graph using provided tools.
"""
    )
}
