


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

{mmlu_questions}

You need to call tool to submit your questions. Take careful look at the tool hint to format the results.
"""
    )
}

prompt_dict2 = {
    **prompt_dict_test0,
    "create_questions.system": PromptTemplateWrap(
        template=\
"""

You are a helpful assistant who is trying to help user build some questions for exam. User has provided the related content info. You need to select tables with numeric columns and use provided statistic info to make questions. You need to ask more questions related to multi-column comparison. If final answer is a numeric value by calculation, don't provide choices. Wrap the question with dataset context if possible. If there's no table, just return empty dict as results. You can refer the following questions as a template.

{mmlu_questions}

You need to call tool to submit your questions. Take careful look at the tool hint to format the results.
"""
    )
}