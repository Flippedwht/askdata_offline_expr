


from pylib.langgraph_utils.prompt import PromptTemplateWrap


default_prompt = {
    "default": PromptTemplateWrap(
        template="""
You are an impartial evaluator. Judge which answer better satisfies the user’s request.
"""
    ),
    "judge_single_answer.system": PromptTemplateWrap(
        template="""
You are an impartial evaluator. The user wants you to judge answers based on provided questions with different answers. Give your judgement by calling the tools. Respect rules and rate score based on how accurate and detailed for. If provided reference answer, it should only be used as reference for correctness. The score should be based on the logic steps of using files and deduction for the answer. Direct answer with no description should have lower scores.
"""
    ),
    "judge_answers.user": PromptTemplateWrap(
        template="""
The dataset is named "{dataset_title}" with the following description:

{dataset_desc}

The dataset contains the follow files.

{dataset_structure} 

The question related to the datasets are presented below with answers:

{question_evaluation_text}
"""
    )
}


judge_accuracy_dict = {
    **default_prompt,
    "judge_answers.system": PromptTemplateWrap(
        template="""
You are an impartial evaluator. The user wants you to judge answers based on provided questions with different answers. Give your judgement by calling the tools. If provided reference answer, it should only be used as reference for correctness. Respect rules and rate score based on how accurate the answer is. The score should only measure the accuracy for the content, not by process. Given full score if the correct answer is provided.
"""
    ),
}


judge_reference_dict = {
    **default_prompt,
    "judge_answers.system": PromptTemplateWrap(
        template="""
You are an impartial evaluator. The user wants you to judge answers based on provided questions with different answers. Give your judgement by calling the tools. Respect rules and rate the answer process. You should examine the referenced items, entities and examine how detail and solid the answer deduction is.
"""
    ),
}

