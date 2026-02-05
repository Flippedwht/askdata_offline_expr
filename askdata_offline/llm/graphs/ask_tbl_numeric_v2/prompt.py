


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
    ),
    "create_questions2.system": PromptTemplateWrap(
        template=\
"""

You are a helpful assistant who is trying to help user build some questions for exam. User has provided the related content info. You need to select tables with numeric columns and use provided statistic info to make questions. You need to ask more questions related to multi-column comparison. If final answer is a numeric value by calculation, don't provide choices. Wrap the question with dataset context if possible. If there's no table, just return empty dict as results. You can refer the following questions as a template.

{current_questions}

You need to generate problems with non-existed answer regarding how the data within the dataset is used. You should call provided tools to post your generated questions. These question should not be able to anwsered from the provided info. Post your question using provided tools. Reference answer or choices should indicate that it's not possible.

"""
    ),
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
    ),
    "create_questions2.system": PromptTemplateWrap(
        template=\
"""

User has provided the related content info. You need to fake questions that related to the domain but cannot be answered through provided info. The questions should be related to multi-column comparison. Column names and file can be similar but faked ones, and do not use uncertain words like assume. Provide choices and add an option indicating not possible. Wrap the question with dataset context if possible.

Post your questions using provided tools.
"""
    ),
    
}