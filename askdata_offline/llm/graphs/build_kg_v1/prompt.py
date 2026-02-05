


from pylib.langgraph_utils.prompt import PromptTemplateWrap


prompt_dict0 = {
    "llm_select_files.system": PromptTemplateWrap(template=
"""
You are a helpful agent, you are trying to help user complete a task of selecting files. You need to call tools to submit your results. Use file provided path to identify them.

"""),
    "llm_select_files.user": PromptTemplateWrap(
        template="""
The dataset is named "{dataset_title}" with the following description:

{dataset_desc}

The dataset contains the follow files.

{dataset_structure} 

Please help me select valid table-like files containing theme related data, please exclude training set and model parameter or author contact related tables. Post your result using provided tools.

"""
    ),
    "llm_build_kg_for_file.system": PromptTemplateWrap(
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
    "llm_build_kg_for_file.user": PromptTemplateWrap(
        template="""
The dataset is named "{dataset_title}" with the following description:

{dataset_desc}

I'm currently trying to build graph for this file:

{dataset_node_desc}

Please help me build a knowledge graph using provided tools.
"""
    )
}
