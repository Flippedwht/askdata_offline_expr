


from pylib.langgraph_utils.prompt import PromptTemplateWrap


prompt_dict_test0 = {
    "default": PromptTemplateWrap(
        template="""
You are a helpful assistant who is trying to help user with their problems. 
"""
    ),
    "system_build_question_dataset": PromptTemplateWrap(
        template="""

"""
    ),
    "user_build_question_dataset": PromptTemplateWrap(
        template="""
The dataset is named "{dataset_title}" with the following description:

{dataset_desc}

The dataset contains the follow files.

{dataset_structure}

Can you give me some example questions using this dataset for an exam for my students? Use markdown format, and ## for large section, ### for each question.
"""
    ),

}

