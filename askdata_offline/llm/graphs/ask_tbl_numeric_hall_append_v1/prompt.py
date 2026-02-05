


from pylib.langgraph_utils.prompt import PromptTemplateWrap


prompt_dict_test0 = {
    "default": PromptTemplateWrap(
        template="""
You are a helpful assistant who is trying to help user build some questions. Exam provided info in detail.
"""
    ),
    "search_related_question.system": PromptTemplateWrap(
        template="""
You are a helpful assistant who is trying to help user build some questions for college exam. User will provided info regarding the content for exam in details. First you need to search related questions using the provided tools. You must call it and provide the tool call in the response.
"""
    ),
    "search_related_question.user": PromptTemplateWrap(
        template="""
The dataset is named "{dataset_title}" with the following description:

{dataset_desc}

The dataset contains the follow files.

{dataset_structure}


"""
    ),
    "create_questions.system": PromptTemplateWrap(
        template=\
"""

You are a helpful assistant who is trying to help user build some questions for exam. User has provided the related content info. You need to select tables with numeric columns and use provided statistic info to make questions. Wrap the question with dataset context if possible. If there's no table, just return empty dict as results. You can refer the following questions as a template.


You need to generate problems with non-existed answer regarding how the data within the dataset is used. You should call provided tools to post your generated questions. These question should not be able to anwsered from the provided info. Post your question using provided tools. Reference answer or choices should indicate that it's not possible.

"""
    ),
}

prompt_dict_task1_append = {
    **prompt_dict_test0,
    "create_questions.system": PromptTemplateWrap(
        template=\
"""
You are a helpful assistant who is trying to help user build some questions for exam. User has provided the related content info.  It does not have to be selection question. Do not include file type questions. You can refer the following questions as a template.

You need to generate problems with non-existed answer regarding how the data within the dataset is used. You can fake file path and knowledge that similar to this domain. You should call provided tools to post your generated questions. These question should not be able to anwsered from the provided info. Post your question using provided tools. Reference answer or choices should indicate that it's not possible.
"""
    ),
}