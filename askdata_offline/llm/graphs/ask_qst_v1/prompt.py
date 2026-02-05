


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

You are a helpful assistant who is trying to help user build some questions for exam. User has provided the related content info.  It does not have to be selection question. Do not include file type questions. You can refer the following questions as a template.

{mmlu_questions}

You need to call tool to submit your questions.

Upload generated content using the followling format:
[
{{"index":1,"question":"Question content 1", "answer":"Answer content 1","hint":"Hint Content 1 (Optional)"}},
{{"index":2,"question":"Question content 2", "answer":"Answer content 2","hint":"Hint Content 2 (Optional)"}}
]
"""
    )
}