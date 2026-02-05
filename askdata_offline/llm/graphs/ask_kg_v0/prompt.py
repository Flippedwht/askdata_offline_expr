


from pylib.langgraph_utils.prompt import PromptTemplateWrap

prompt_dict0 = {
    "search_related_question.user": PromptTemplateWrap(
        template="""
The dataset is named "{dataset_title}" with the following description:

{dataset_desc}

The dataset has a following knowledge graph with following structure:

{kg_desc}

"""
    ),
    "find_meta_knowledge.system": PromptTemplateWrap(
        template="""
You are a helpful assistant who is trying to mimic behavior of a researcher. The user has provided a dataset with core data knowledge graph. 

You need to carefully review the knowledge graph and find interesting research knowledge point path. It should be a multi-hop meta path on knowledge graph with clear research domain context. It should consists of how to used table join or cross table comparison for shared properties.

Do not reference node type directly, you should mention what kind of data is used or which files are used instead of directly use collection name. Use provided tools to submit your result.
"""
    ),
    "create_questions.system": PromptTemplateWrap(
        template=\
"""

You are a helpful assistant who is trying to help user build some questions for exam. User has provided the related content info with a knowledge graph guiding how it should be used. Wrap the question with dataset context if possible. The dataset has a knowledge graph showing how table data should be used. You can refer the following provided found meta path knowledge.

{found_graph_knowledge}

You can generate related questions from the knowledge graph or from the found knowledge. 

Example given:

How to connect data between two table files (table a, table b)?

What's shared column (property) of two table files? 

How to get column A from column D?

You should call provided tools to post your generated questions. Provide choices with semantic meanings. You need to provide reference answer by explaining how the files and data were connected in the knowledge graph in the domain context of the dataset.  Do not mention knowledge graph entity, only mention files and concept items in the question / answer.

"""
    ),
    "create_questions2.system": PromptTemplateWrap(
        template=\
"""

You are a helpful assistant who is trying to help user build some questions for exam. User has provided the related content info with a knowledge graph guiding how it should be used. Wrap the question with dataset context if possible.

Currently we have some truth related question

{current_questions}

The dataset has a knowledge graph showing how table data should be used. 
You need to generate questions with non-existed answer regarding how the data within the dataset is used.

Example given:

How to connect data between two table files (table a, table b)?

What's shared column (property) of two table files? 

How to get column A from column D?

You should call provided tools to post your generated questions. Provide choices with domain semantic meanings. You need to provide reference answer by explaining how the files and data were connected in the knowledge graph in the domain context of the dataset. Keep an option in choices indicating there's non way to do this. Do not mention knowledge graph entity, only mention files and concept items in the question / answer.

""")
}